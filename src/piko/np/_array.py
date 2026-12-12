"""Dense arrays with shared storage and element strides."""

import math
import operator
from itertools import repeat

from piko.np._dtype import _cast, _infer
from piko.np._dtype import dtype as _dtype


def _shape(shape, *, infer=False):
    if not isinstance(shape, (tuple, list)):
        shape = (shape,)
    shape = tuple(operator.index(n) for n in shape)
    if any(n < (-1 if infer else 0) for n in shape):
        raise ValueError("negative dimensions are not allowed")
    return shape


def _strides(shape):
    result = []
    step = 1
    for size in reversed(shape):
        result.append(step)
        step *= size
    return tuple(reversed(result))


def _offsets(shape, strides, start):
    if 0 in shape:
        return
    if not shape:
        yield start
    elif len(shape) == 1:
        for i in range(shape[0]):
            yield start + i * strides[0]
    else:
        for i in range(shape[0]):
            yield from _offsets(shape[1:], strides[1:], start + i * strides[0])


def _broadcast_shape(*arrays):
    # Align trailing axes. A singleton may also expand to an empty axis.
    shape = [1] * max(a.ndim for a in arrays)
    for a in arrays:
        for i, size in enumerate(a.shape, -a.ndim):
            if shape[i] == 1:
                shape[i] = size
            elif size not in (1, shape[i]):
                raise ValueError("operands could not be broadcast together")
    return tuple(shape)


def _view(data, shape, dtype, strides=None, offset=0):
    a = object.__new__(ndarray)
    a._data = data
    a._shape = shape
    a._dtype = dtype
    a._strides = _strides(shape) if strides is None else strides
    a._offset = offset
    return a


def _result(values, shape, dtype):
    cast = _cast(dtype, wrap=True)
    data = [cast(x) for x in values]
    return _view(data, shape, dtype) if shape else data[0]


def _flatten(values, data):
    if isinstance(values, ndarray):
        data.extend(values._flat())
        return values.shape
    if not isinstance(values, (tuple, list, range)):
        data.append(values)
        return ()

    inner = None
    for value in values:
        shape = _flatten(value, data)
        if inner is not None and inner != shape:
            raise ValueError("ragged arrays are not supported")
        inner = shape
    return (len(values),) + (inner or ())


def asarray(a, dtype=None):
    """Reuse an array when its dtype is unchanged, copying other inputs."""
    if dtype is not None:
        dtype = _dtype(dtype)
    if isinstance(a, ndarray):
        return a if dtype is None or dtype == a.dtype else a.astype(dtype)

    from piko import DataFrame, Series

    if isinstance(a, (Series, DataFrame)):
        return a.to_numpy(dtype=dtype)

    if hasattr(a, "tolist") and hasattr(a, "shape") and hasattr(a, "dtype"):
        # Preserve widths and trailing dimensions of empty external arrays.
        shape = _shape(a.shape)
        if dtype is None:
            dtype = _dtype(a.dtype.name)
        a = a.tolist()
    else:
        shape = None

    data = []
    nested_shape = _flatten(a, data)
    if shape is None:
        shape = nested_shape
    elif math.prod(shape) != len(data):
        raise ValueError("array shape does not match data")
    if dtype is None:
        dtype = _infer(data)
    cast = _cast(dtype)
    for i, value in enumerate(data):
        data[i] = cast(value)
    return _view(data, shape, dtype)


def array(object, dtype=None, *, copy=True):
    """Create an array from a scalar, rectangular sequence, or Piko object."""
    result = asarray(object, dtype)
    return result.copy() if copy and result is object else result


def _binary(op, *, reverse=False, inplace=False):
    def method(self, other):
        from piko.np._ops import _apply

        result = (
            _apply(op, other, self) if reverse else _apply(op, self, other)
        )
        if not inplace:
            return result

        result = asarray(result)
        if result.shape != self.shape:
            raise ValueError("in-place operation cannot expand an array")
        if result.dtype.startswith("float") and not self.dtype.startswith(
            "float"
        ):
            raise TypeError(
                "cannot store floating-point result in integer array"
            )
        self[...] = result
        return self

    return method


class ndarray:
    """A homogeneous, multidimensional array. Basic slices share storage."""

    def __init__(self, shape, dtype=float):
        self._shape = _shape(shape)
        self._dtype = _dtype(dtype)
        self._strides = _strides(self.shape)
        self._offset = 0
        self._data = [_cast(self.dtype)(0)] * self.size

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def T(self):
        return self.transpose()

    def __len__(self):
        if not self.ndim:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __iter__(self):
        if not self.ndim:
            raise TypeError("iteration over a 0-d array")
        for i in range(len(self)):
            yield self[i]

    def __bool__(self):
        if self.size != 1:
            raise ValueError("the truth value of an array is ambiguous")
        return bool(self.item())

    def __repr__(self):
        return f"array({self.tolist()!r}, dtype={self.dtype!r})"

    def __array__(self, dtype=None, copy=None):
        """NumPy calls this hook when explicitly converting a Piko array."""
        if copy is False:
            raise ValueError(
                "converting list storage to NumPy requires a copy"
            )
        import numpy

        return numpy.array(
            list(self._flat()),
            dtype=dtype if dtype is not None else self.dtype,
        ).reshape(self.shape)

    def _flat(self):
        if self._strides == _strides(self.shape):
            if self._offset == 0 and self.size == len(self._data):
                return iter(self._data)
            return (
                self._data[i]
                for i in range(self._offset, self._offset + self.size)
            )
        return (self._data[i] for i in self._indices())

    def _indices(self):
        return _offsets(self.shape, self._strides, self._offset)

    def _broadcast(self, shape):
        if self.shape == shape:
            return self._flat()
        if self.ndim > len(shape):
            raise ValueError("cannot broadcast to fewer dimensions")

        # An expanded axis reads the same element at every position.
        strides = [0] * len(shape)
        for i, size in enumerate(self.shape, -self.ndim):
            if size == shape[i]:
                strides[i] = self._strides[i]
            elif size != 1:
                raise ValueError("incompatible array shapes")
        if self.size == 1:
            return repeat(self.item(), math.prod(shape))
        return (self._data[i] for i in _offsets(shape, strides, self._offset))

    def item(self):
        if self.size != 1:
            raise ValueError("item() requires exactly one element")
        return self._data[self._offset]

    def tolist(self):
        if self.ndim == 0:
            return self.item()
        if self.ndim == 1:
            return list(self._flat())
        return [row.tolist() for row in self]

    def astype(self, dtype):
        dtype = _dtype(dtype)
        cast = _cast(dtype, wrap=True)
        return _view([cast(x) for x in self._flat()], self.shape, dtype)

    def copy(self):
        return _view(list(self._flat()), self.shape, self.dtype)

    def reshape(self, *shape):
        shape = _shape(shape[0] if len(shape) == 1 else shape, infer=True)
        if -1 in shape:
            known = -math.prod(shape)
            if shape.count(-1) != 1 or not known:
                raise ValueError("cannot infer array shape")
            shape = tuple(self.size // known if n == -1 else n for n in shape)
        if math.prod(shape) != self.size:
            raise ValueError("cannot reshape array to requested shape")
        if shape == self.shape:
            return _view(
                self._data, shape, self.dtype, self._strides, self._offset
            )
        if self._strides != _strides(self.shape):
            return _view(list(self._flat()), shape, self.dtype)
        return _view(self._data, shape, self.dtype, offset=self._offset)

    def flatten(self):
        return _view(list(self._flat()), (self.size,), self.dtype)

    def ravel(self):
        return (
            self.reshape(-1)
            if self._strides == _strides(self.shape)
            else self.flatten()
        )

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = axes[0]
        elif not axes:
            axes = tuple(reversed(range(self.ndim)))
        axes = tuple(self._axis(axis) for axis in axes)
        if sorted(axes) != list(range(self.ndim)):
            raise ValueError("axes must be a permutation of array dimensions")
        return _view(
            self._data,
            tuple(self.shape[i] for i in axes),
            self.dtype,
            tuple(self._strides[i] for i in axes),
            self._offset,
        )

    def _axis(self, axis):
        axis = operator.index(axis)
        if not -self.ndim <= axis < self.ndim:
            raise IndexError("axis out of bounds")
        return axis % self.ndim

    def squeeze(self, axis=None):
        axes = (
            [i for i, n in enumerate(self.shape) if n == 1]
            if axis is None
            else [self._axis(axis)]
        )
        if any(self.shape[i] != 1 for i in axes):
            raise ValueError("cannot squeeze an axis with size other than one")
        return self._slice(
            tuple(0 if i in axes else slice(None) for i in range(self.ndim))
        )

    def _slice(self, key):
        key = key if isinstance(key, tuple) else (key,)
        missing = self.ndim - sum(
            k is not None and k is not Ellipsis for k in key
        )
        if missing < 0 or sum(k is Ellipsis for k in key) > 1:
            raise IndexError("invalid number of array indices")
        padding = (slice(None),) * missing
        for i, k in enumerate(key):
            if k is Ellipsis:
                key = key[:i] + padding + key[i + 1 :]
                break
        else:
            key += padding

        offset = self._offset
        shape, strides = [], []
        axes = iter(zip(self.shape, self._strides))
        for k in key:
            if k is None:
                shape.append(1)
                strides.append(0)
                continue

            size, stride = next(axes)
            if isinstance(k, slice):
                start, stop, step = k.indices(size)
                shape.append(len(range(start, stop, step)))
                strides.append(stride * step)
                offset += start * stride
            else:
                if isinstance(k, bool):
                    raise IndexError("use a boolean array for masking")
                index = operator.index(k)
                if not -size <= index < size:
                    raise IndexError("array index out of bounds")
                offset += (index % size) * stride
        return _view(
            self._data, tuple(shape), self.dtype, tuple(strides), offset
        )

    def _selection(self, key):
        key = (
            asarray(key, dtype=int)
            if isinstance(key, list) and not key
            else asarray(key)
        )
        if key.dtype == "bool":
            if not key.ndim or self.shape[: key.ndim] != key.shape:
                raise IndexError("boolean index does not match array shape")
            # A mask over leading axes selects all trailing cells per match.
            tail = self.shape[key.ndim :]
            starts = _offsets(
                key.shape, self._strides[: key.ndim], self._offset
            )
            selected = [i for i, keep in zip(starts, key._flat()) if keep]
            strides = self._strides[key.ndim :]
            return (len(selected), *tail), (
                i for start in selected for i in _offsets(tail, strides, start)
            )
        if key.dtype.startswith(("int", "uint")) and key.ndim == 1:
            return (key.size, *self.shape[1:]), [
                i for j in key._flat() for i in self._slice(j)._indices()
            ]
        raise IndexError("expected a boolean mask or integer vector")

    def __getitem__(self, key):
        if isinstance(key, (list, ndarray)):
            shape, indices = self._selection(key)
            return _view([self._data[i] for i in indices], shape, self.dtype)
        view = self._slice(key)
        return view if view.ndim or key is Ellipsis else view.item()

    def __setitem__(self, key, value):
        if isinstance(key, (list, ndarray)):
            shape, indices = self._selection(key)
        else:
            view = self._slice(key)
            shape, indices = view.shape, view._indices()
        cast = _cast(self.dtype)
        # Snapshot before writing so overlapping assignments read old values.
        values = [cast(x) for x in asarray(value)._broadcast(shape)]
        for i, x in zip(indices, values, strict=True):
            self._data[i] = x

    __add__ = _binary(operator.add)
    __radd__ = _binary(operator.add, reverse=True)
    __iadd__ = _binary(operator.add, inplace=True)
    __sub__ = _binary(operator.sub)
    __rsub__ = _binary(operator.sub, reverse=True)
    __isub__ = _binary(operator.sub, inplace=True)
    __mul__ = _binary(operator.mul)
    __rmul__ = _binary(operator.mul, reverse=True)
    __imul__ = _binary(operator.mul, inplace=True)
    __truediv__ = _binary(operator.truediv)
    __rtruediv__ = _binary(operator.truediv, reverse=True)
    __itruediv__ = _binary(operator.truediv, inplace=True)
    __floordiv__ = _binary(operator.floordiv)
    __rfloordiv__ = _binary(operator.floordiv, reverse=True)
    __ifloordiv__ = _binary(operator.floordiv, inplace=True)
    __mod__ = _binary(operator.mod)
    __rmod__ = _binary(operator.mod, reverse=True)
    __imod__ = _binary(operator.mod, inplace=True)
    __pow__ = _binary(operator.pow)
    __rpow__ = _binary(operator.pow, reverse=True)
    __ipow__ = _binary(operator.pow, inplace=True)
    __and__ = _binary(operator.and_)
    __rand__ = _binary(operator.and_, reverse=True)
    __iand__ = _binary(operator.and_, inplace=True)
    __or__ = _binary(operator.or_)
    __ror__ = _binary(operator.or_, reverse=True)
    __ior__ = _binary(operator.or_, inplace=True)
    __eq__ = _binary(operator.eq)
    __ne__ = _binary(operator.ne)
    __lt__ = _binary(operator.lt)
    __le__ = _binary(operator.le)
    __gt__ = _binary(operator.gt)
    __ge__ = _binary(operator.ge)

    def __invert__(self):
        op = operator.not_ if self.dtype == "bool" else operator.invert
        return _result(map(op, self._flat()), self.shape, self.dtype)

    def __neg__(self):
        return _result(map(operator.neg, self._flat()), self.shape, self.dtype)

    def __abs__(self):
        return _result(map(abs, self._flat()), self.shape, self.dtype)

    def __matmul__(self, other):
        from piko.np._ops import matmul

        return matmul(self, other)

    def __rmatmul__(self, other):
        from piko.np._ops import matmul

        return matmul(other, self)

    def sum(self, axis=None, *, keepdims=False):
        from piko.np._reduce import sum

        return sum(self, axis, keepdims=keepdims)

    def mean(self, axis=None, *, keepdims=False):
        from piko.np._reduce import mean

        return mean(self, axis, keepdims=keepdims)

    def min(self, axis=None, *, keepdims=False):
        from piko.np._reduce import min

        return min(self, axis, keepdims=keepdims)

    def max(self, axis=None, *, keepdims=False):
        from piko.np._reduce import max

        return max(self, axis, keepdims=keepdims)

    def std(self, axis=None, ddof=0, *, keepdims=False):
        from piko.np._reduce import std

        return std(self, axis, ddof=ddof, keepdims=keepdims)

    def var(self, axis=None, ddof=0, *, keepdims=False):
        from piko.np._reduce import var

        return var(self, axis, ddof=ddof, keepdims=keepdims)
