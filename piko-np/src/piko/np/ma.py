"""Masked numeric arrays. A true entry in the Boolean mask hides one cell."""

import operator

from piko.np import _reduce
from piko.np._array import _is_masked, _view, asarray, ndarray
from piko.np._creation import full
from piko.np._dtype import _cast

isMaskedArray = _is_masked


def getdata(a):
    return asarray(a.data if isMaskedArray(a) else a)


def getmaskarray(a):
    if not isMaskedArray(a):
        return full(asarray(a).shape, False)
    mask = asarray(a.mask, dtype=bool)
    if mask.shape == a.shape:
        return mask
    return full(a.shape, mask.item())


def _has_mask(data):
    if isinstance(data, (tuple, list)):
        return any(_has_mask(item) for item in data)
    return isMaskedArray(data)


def _nested_mask(data):
    if isinstance(data, (tuple, list)):
        return [_nested_mask(item) for item in data]
    if isMaskedArray(data):
        return getmaskarray(data).tolist()
    if hasattr(data, "shape"):
        return full(data.shape, False).tolist()
    return False


class MaskedArray(ndarray):
    """Keep data and mask aligned through slicing, indexing and assignment."""

    def __init__(self, data, mask=False, dtype=None, *, copy=False):
        source = data
        # A sequence can contain individual masked scalars or masked rows.
        if isinstance(data, (list, tuple)) and _has_mask(data):
            mask = asarray(_nested_mask(data), bool) | mask
        data = asarray(data.data if isMaskedArray(data) else data, dtype)
        if copy:
            data = data.copy()

        if mask is False and isMaskedArray(source):
            mask = getmaskarray(source)
        else:
            mask = asarray(mask, bool)
            if mask.shape != data.shape:
                if mask.size == 1:
                    mask = full(data.shape, mask.item())
                elif mask.size == data.size:
                    mask = mask.reshape(data.shape)
                else:
                    raise ValueError("mask and data sizes differ")
            if isMaskedArray(source):
                mask = mask | getmaskarray(source)

        self.data = data
        self.mask = mask.copy() if copy else mask
        self._data, self._dtype = data._data, data.dtype
        self._shape, self._strides, self._offset = (
            data.shape,
            data._strides,
            data._offset,
        )

    def __getitem__(self, key):
        data = self.data[key]
        missing = self.mask[key]
        if isinstance(data, ndarray):
            return MaskedArray(data, missing)
        return masked if missing else data

    def __setitem__(self, key, value):
        if self is masked:
            raise TypeError("cannot assign to the masked singleton")
        if value is masked:
            self.mask[key] = True
            return
        if isMaskedArray(value):
            self.data[key] = value.data
            self.mask[key] = value.mask
        else:
            self.data[key] = value
            self.mask[key] = False

    def __bool__(self):
        if self.size == 1 and self.mask.item():
            return False
        return bool(self.data)

    def __repr__(self):
        if self is masked:
            return "masked"
        return f"masked_array({self.data.tolist()!r}, mask={self.mask.tolist()!r}, dtype={self.dtype!r})"

    def tolist(self, fill_value=None):
        data = [
            fill_value if missing else x
            for x, missing in zip(self._flat(), self.mask._flat())
        ]
        return _view(data, self.shape, self.dtype).tolist()

    def filled(self, fill_value=None):
        if fill_value is None:
            fill_value = {
                "f": 1e20,
                "c": 1e20 + 0j,
                "O": "?",
                "i": 999999,
                "u": 999999,
                "b": True,
            }[self.dtype.kind]
            fill_value = _cast(self.dtype, wrap=True)(fill_value)
        result = self.data.copy()
        if self.mask.any():
            if self.ndim == 0:
                result[...] = fill_value
            else:
                result[self.mask] = fill_value
        return result

    def compressed(self):
        return self.data.ravel()[~self.mask.ravel()]

    def count(self, axis=None, *, keepdims=False):
        return count(self, axis, keepdims=keepdims)

    def copy(self):
        return MaskedArray(self.data.copy(), self.mask.copy())

    def astype(self, dtype, *, copy=True):
        return MaskedArray(
            self.data.astype(dtype, copy=copy),
            self.mask.copy() if copy else self.mask,
        )

    def reshape(self, *shape):
        return MaskedArray(
            self.data.reshape(*shape), self.mask.reshape(*shape)
        )

    def transpose(self, *axes):
        return MaskedArray(
            self.data.transpose(*axes), self.mask.transpose(*axes)
        )

    def squeeze(self, axis=None):
        return MaskedArray(self.data.squeeze(axis), self.mask.squeeze(axis))

    def flatten(self):
        return MaskedArray(self.data.flatten(), self.mask.flatten())

    def ravel(self):
        return MaskedArray(self.data.ravel(), self.mask.ravel())

    def sort(self, axis=-1):
        # Sorting only the underlying values would detach them from their mask.
        raise NotImplementedError("masked sort")

    def __neg__(self):
        return MaskedArray(-self.data, self.mask.copy())

    def __abs__(self):
        return MaskedArray(abs(self.data), self.mask.copy())

    def __invert__(self):
        return MaskedArray(~self.data, self.mask.copy())


array = masked_array = MaskedArray
masked = MaskedArray(0.0, True)


def masked_invalid(a, copy=True):
    from piko.np._ops import isfinite

    return MaskedArray(a, ~isfinite(getdata(a)), copy=copy)


def count(a, axis=None, *, keepdims=False):
    # Count visible cells directly without materializing an inverted mask.
    return _reduce._reduce(
        getmaskarray(a),
        lambda group: group.count(False),
        axis,
        keepdims,
        dtype=int,
    )


def count_masked(a, axis=None, *, keepdims=False):
    return _reduce.sum(getmaskarray(a), axis, keepdims=keepdims)


def _binary(op, left, right):
    from piko.np._ops import _apply

    a = left.data if isMaskedArray(left) else left
    b = right.data if isMaskedArray(right) else right
    result = _apply(op, a, b)

    # With one mask (or a self-product), avoid allocating a second mask
    # of all False. Always give the result an independent, broadcast mask.
    if left is right or not isMaskedArray(left) or not isMaskedArray(right):
        mask = getmaskarray(left if isMaskedArray(left) else right)
        shape = getattr(result, "shape", ())
        missing = _view(list(mask._broadcast(shape)), shape, "bool")
    else:
        missing = getmaskarray(left) | getmaskarray(right)
    if op in (operator.truediv, operator.floordiv, operator.mod):
        missing = missing | (asarray(b) == 0)
    if not isinstance(result, ndarray):
        return masked if missing else result
    return MaskedArray(result, missing)


sum = _reduce.sum
mean = _reduce.mean
min = _reduce.min
max = _reduce.max
std = _reduce.std
var = _reduce.var
