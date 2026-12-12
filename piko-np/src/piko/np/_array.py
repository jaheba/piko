"""Dense arrays with shared storage and element strides."""

import math
import operator
import struct
from itertools import repeat

from piko.np._dtype import _cast, _infer, float64, number
from piko.np._dtype import dtype as _dtype
from piko.np.exceptions import AxisError


def _axis_index(axis, ndim):
    axis = operator.index(axis)
    if not -ndim <= axis < ndim:
        raise AxisError(
            f"axis {axis} is out of bounds for array of dimension {ndim}"
        )
    return axis % ndim


def _axes(axis, ndim):
    axes = axis if isinstance(axis, tuple) else (axis,)
    axes = tuple(_axis_index(i, ndim) for i in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("repeated axis")
    return axes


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
    a._dtype = _dtype(dtype)
    a._strides = _strides(shape) if strides is None else strides
    a._offset = offset
    return a


def _result(values, shape, dtype):
    cast = _cast(dtype, wrap=True)
    data = list(map(cast, values))
    # Keep a duration's unit even for a scalar NaT (stored as None).
    if shape or dtype.startswith(("datetime64", "timedelta64")):
        return _view(data, shape, dtype)
    # Preserve the width of reduction results passed to other constructors.
    return data[0] if dtype == "object" else _dtype(dtype).type(data[0])


def _flatten(values, data):
    if (
        not isinstance(values, (ndarray, number))
        and hasattr(values, "tolist")
        and hasattr(values, "dtype")
    ):
        values = values.tolist()
    if isinstance(values, ndarray):
        data.extend(values._flat())
        return values.shape
    if not isinstance(values, (tuple, list, range)):
        data.append(values)
        return ()

    inner = None
    for value in values:
        if type(value) in (int, float, bool) or isinstance(value, number):
            data.append(value)
            shape = ()
        else:
            shape = _flatten(value, data)
        if inner is not None and inner != shape:
            raise ValueError("ragged arrays are not supported")
        inner = shape
    return (len(values),) + (inner or ())


def _is_masked(a):
    """Test whether the input exposes both data and a mask."""
    # External NumPy masked arrays expose this same data and mask protocol.
    return (
        hasattr(a, "mask")
        and hasattr(a, "data")
        and hasattr(a, "shape")
        and not callable(a.mask)
    )


def _asanyarray(a):
    """Preserve masked inputs where the operation can carry a mask."""
    if isinstance(a, ndarray):
        return a
    if _is_masked(a):
        from piko.np.ma import MaskedArray

        return MaskedArray(a)
    return asarray(a)


def _write_out(result, out):
    if out is None:
        return result
    if out.shape != getattr(result, "shape", ()):
        raise ValueError("output shape does not match result")
    if (
        type(out) is ndarray
        and type(result) is ndarray
        and out.dtype == result.dtype
        and out._contiguous()
    ):
        # Slice assignment keeps existing views alive and snapshots aliases.
        out._data[out._offset : out._offset + out.size] = result._flat()
    else:
        out[...] = result
    return out


def _buffer_scalar(interface):
    # Only read Python buffers. A (pointer, readonly) tuple would require
    # unchecked access to foreign storage.
    data = interface.get("data")
    code = interface["typestr"]
    if isinstance(data, tuple) or interface["shape"] != ():
        raise TypeError("expected a scalar backed by a buffer")
    formats = {
        "i1": "b",
        "i2": "h",
        "i4": "i",
        "i8": "q",
        "u1": "B",
        "u2": "H",
        "u4": "I",
        "u8": "Q",
        "f2": "e",
        "f4": "f",
        "f8": "d",
    }
    if code[1:] not in formats or code[0] not in "<>=|":
        raise TypeError(f"unsupported buffer dtype {code!r}")
    kind, width = code[1], int(code[2:])
    order = "=" if code[0] == "|" else code[0]
    (value,) = struct.unpack_from(
        order + formats[code[1:]], data, interface.get("offset", 0)
    )
    name = {"i": "int", "u": "uint", "f": "float"}[kind]
    return value, _dtype(f"{name}{width * 8}")


def asarray(a, dtype=None):
    """Convert input to an array, reusing a matching Piko array when possible.

    For a masked array this exposes the data without the mask.
    """
    if dtype is not None:
        dtype = _dtype(dtype)
    # asarray deliberately exposes the underlying values of a masked array.
    if _is_masked(a):
        a = a.data
    if isinstance(a, ndarray):
        return a if dtype is None or dtype == a.dtype else a.astype(dtype)

    # A flat double vector needs neither recursive shape discovery nor
    # promotion. Normalize scalar subclasses so storage holds plain floats.
    if (
        isinstance(a, (list, tuple))
        and dtype in (None, "float64")
        and set(map(type, a)) <= {float, float64}
    ):
        return _view(list(map(float, a)), (len(a),), "float64")

    from piko import DataFrame, Series

    if isinstance(a, (Series, DataFrame)):
        return a.to_numpy(dtype=dtype)

    if hasattr(a, "tolist") and hasattr(a, "shape") and hasattr(a, "dtype"):
        # Preserve widths and trailing dimensions of empty external arrays.
        shape = _shape(a.shape)
        if dtype is None:
            dtype = _dtype(a.dtype)
        if dtype == "object" and hasattr(a, "flat") and a.dtype.kind == "O":
            # Nested objects in existing cells are values, not extra axes.
            return _view(list(a.flat), shape, dtype)
        a = a.tolist()
    elif hasattr(a, "__array_interface__"):
        a, source_dtype = _buffer_scalar(a.__array_interface__)
        dtype = dtype or source_dtype
        shape = ()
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
    """Create an array from a scalar, rectangular sequence, Series, or frame.

    By default, copy existing arrays. With copy=False, reuse storage when
    possible. Masked input exposes the underlying values.
    """
    result = asarray(object, dtype)
    return (
        result.copy()
        if copy and (result is object or _is_masked(object))
        else result
    )


def _binary(op, *, reverse=False, inplace=False):
    def method(self, other):
        """Apply the operator elementwise after broadcasting the operands.

        In-place operators update the original storage and cannot expand
        the array's shape.
        """
        from piko.np._ops import _apply

        result = (
            _apply(op, other, self) if reverse else _apply(op, self, other)
        )
        if not inplace:
            return result

        if not isinstance(result, ndarray):
            result = asarray(result)
        if result.shape != self.shape:
            raise ValueError("in-place operation cannot expand an array")
        if result.dtype.kind == "f" and self.dtype.kind not in "fcO":
            raise TypeError(
                "cannot store floating-point result in integer array"
            )
        self[...] = result
        return self

    return method


def _index_array(key):
    return isinstance(key, (list, ndarray)) or (
        hasattr(key, "ndim") and key.ndim > 0 and hasattr(key, "tolist")
    )


def _index_values(key):
    if isinstance(key, list) and not key:
        return asarray(key, dtype=int)
    return asarray(key)


def _advanced_index(key):
    return _index_array(key) or (
        isinstance(key, tuple) and any(_index_array(k) for k in key)
    )


class _Flags:
    """Storage order of the current view, ignoring singleton dimensions."""

    def __init__(self, a):
        """Check the row and column contiguity of this view."""
        self.c_contiguous = a._contiguous()
        self.f_contiguous = a._contiguous(fortran=True)


class ndarray:
    """A homogeneous, multidimensional array. Basic slices share storage."""

    @classmethod
    def __get_validators__(cls):
        """Yield a validator for Pydantic's v1 array validation protocol."""

        # GluonTS validates inputs using Pydantic's v1 protocol.
        def validate(value):
            if isinstance(value, cls):
                return value
            if hasattr(value, "shape") and hasattr(value, "dtype"):
                return asarray(value)
            raise TypeError("expected an array")

        yield validate

    def __init__(self, shape, dtype=float):
        """Allocate an array, filling numeric elements with zero."""
        self._shape = _shape(shape)
        self._dtype = _dtype(dtype)
        self._strides = _strides(self.shape)
        self._offset = 0
        zero = "" if self.dtype.kind in "SU" else 0
        self._data = [_cast(self.dtype)(zero)] * self.size

    @property
    def shape(self):
        """Return the axis lengths, or an empty tuple for a scalar."""
        return self._shape

    @property
    def dtype(self):
        """Return the dtype shared by all elements of this array."""
        return self._dtype

    @property
    def ndim(self):
        """Return the number of axes, including axes of length one."""
        return len(self.shape)

    @property
    def size(self):
        """Return the total number of elements across all axes."""
        return math.prod(self.shape)

    @property
    def flags(self):
        """Report whether the current view has contiguous rows or columns."""
        return _Flags(self)

    @property
    def T(self):
        """Return a view with the axes in reverse order."""
        return self.transpose()

    def __len__(self):
        """Return the first axis length. A scalar has no length."""
        if not self.ndim:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __float__(self):
        """Convert a zero-dimensional array to a Python float."""
        if self.ndim:
            raise TypeError("only zero-dimensional arrays convert to scalars")
        return float(self.item())

    def __iter__(self):
        """Yield scalars or subarray views along the first axis."""
        if not self.ndim:
            raise TypeError("iteration over a 0-d array")
        for i in range(len(self)):
            yield self[i]

    def __bool__(self):
        """Test the sole value, raising if the array size differs from one."""
        if self.size != 1:
            raise ValueError("the truth value of an array is ambiguous")
        return bool(self.item())

    def __repr__(self):
        """Show the array's nested values and dtype."""
        return f"array({self.tolist()!r}, dtype={self.dtype!r})"

    def __array__(self, dtype=None, copy=None):
        """NumPy calls this hook when explicitly converting a Piko array."""
        if copy is False:
            raise ValueError(
                "converting list storage to NumPy requires a copy"
            )
        import numpy

        if self.dtype == "object":
            # A sequence inside an object cell must stay one cell.
            result = numpy.fromiter(
                self._flat(), dtype=object, count=self.size
            )
            if dtype is not None:
                result = result.astype(dtype, copy=False)
        else:
            result = numpy.array(
                list(self._flat()),
                dtype=dtype if dtype is not None else self.dtype,
            )
        result = result.reshape(self.shape)
        if not self._contiguous() and self._contiguous(fortran=True):
            return numpy.asfortranarray(result)
        return result

    def _contiguous(self, *, fortran=False):
        # Singleton dimensions never advance, even when their stride is zero.
        if 0 in self.shape:
            return True
        expected = 1
        axes = (
            zip(self.shape, self._strides)
            if fortran
            else zip(reversed(self.shape), reversed(self._strides))
        )
        for size, stride in axes:
            if size > 1 and stride != expected:
                return False
            expected *= size
        return True

    def _flat(self):
        if self._contiguous():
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
        if self.shape == shape or (
            len(shape) > self.ndim
            and (1,) * (len(shape) - self.ndim) + self.shape == shape
        ):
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
        """Return the sole element as a Python value.

        The array must have size one.
        """
        if self.size != 1:
            raise ValueError("item() requires exactly one element")
        return self._data[self._offset]

    def tolist(self):
        """Return nested Python lists or a scalar for a 0-D array."""
        if self.ndim == 0:
            return self.item()
        if self.ndim == 1:
            return list(self._flat())
        return [row.tolist() for row in self]

    def astype(self, dtype, *, copy=True):
        """Return an array converted to dtype.

        With copy=False, reuse this array if its dtype matches.
        """
        if not copy and _dtype(dtype) == self.dtype:
            return self
        dtype = _dtype(dtype)
        cast = _cast(dtype, wrap=True)
        return _view([cast(x) for x in self._flat()], self.shape, dtype)

    def copy(self):
        """Return an independent array in row-major order.

        Object elements are shared.
        """
        return _view(list(self._flat()), self.shape, self.dtype)

    def reshape(self, *shape):
        """Return the requested shape, inferring one dimension marked -1.

        Contiguous inputs share storage with the result. Changing the shape of
        a strided view can require a copy.
        """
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
        if not self._contiguous():
            return _view(list(self._flat()), shape, self.dtype)
        return _view(self._data, shape, self.dtype, offset=self._offset)

    def flatten(self):
        """Return an independent one-dimensional copy in row-major order."""
        return _view(list(self._flat()), (self.size,), self.dtype)

    def ravel(self):
        """Flatten in row-major order, sharing storage when contiguous."""
        return self.reshape(-1) if self._contiguous() else self.flatten()

    def transpose(self, *axes):
        """Return a view with axes permuted or, by default, reversed."""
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
        return _axis_index(axis, self.ndim)

    def squeeze(self, axis=None):
        """Remove all length-one axes or just those specified by axis.

        Selecting an axis whose length differs from one raises ValueError.
        """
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

    def _expand_key(self, key):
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

        return key

    def _slice(self, key):
        key = self._expand_key(key)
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

    def all(self, axis=None, *, keepdims=False, out=None):
        """Test whether every visible value is true along the selected axes."""
        from piko.np._reduce import all

        return _write_out(all(self, axis, keepdims=keepdims), out)

    def any(self, axis=None, *, keepdims=False, out=None):
        """Test whether any visible value is true along the selected axes."""
        from piko.np._reduce import any

        return _write_out(any(self, axis, keepdims=keepdims), out)

    def _selection(self, key):
        from piko.np._indexing import _take_offsets, flatnonzero

        if isinstance(key, tuple):
            if len(key) == 1:
                return self._selection(key[0])
            # Slice the other axes first, then gather along the remaining axis.
            if sum(_index_array(k) for k in key) == 1:
                key = self._expand_key(key)
                i = next(i for i, k in enumerate(key) if _index_array(k))
                view = self._slice(key[:i] + (slice(None),) + key[i + 1 :])
                axis = sum(k is None or isinstance(k, slice) for k in key[:i])
                indices = _index_values(key[i])
                if indices.dtype == "bool":
                    if indices.shape != (view.shape[axis],):
                        raise IndexError("boolean index does not match axis")
                    indices = flatnonzero(indices)
                if indices.dtype.kind not in ("i", "u"):
                    raise IndexError("expected integer indices")
                return _take_offsets(view, indices, axis)

            if len(key) != self.ndim or any(
                isinstance(k, slice) or k is None or k is Ellipsis for k in key
            ):
                raise IndexError("expected one integer array per axis")
            arrays = [_index_values(k) for k in key]
            if any(not a.dtype.startswith(("int", "uint")) for a in arrays):
                raise IndexError("expected integer arrays")
            shape = _broadcast_shape(*arrays)
            # Accumulate strides directly. Validate every coordinate before
            # assignment so late out-of-bounds indices cannot partially write.
            count = math.prod(shape)
            if not count:
                return shape, []
            start = self._offset
            varying = []
            for a, size, stride in zip(arrays, self.shape, self._strides):
                if a.size == 1:
                    index = a.item()
                    if not -size <= index < size:
                        raise IndexError("array index out of bounds")
                    start += (index % size) * stride
                else:
                    varying.append((a, size, stride))

            offsets = [start] * count
            for a, size, stride in varying:
                for i, index in enumerate(a._broadcast(shape)):
                    if not -size <= index < size:
                        raise IndexError("array index out of bounds")
                    offsets[i] += (
                        index if index >= 0 else index + size
                    ) * stride
            return shape, offsets

        key = _index_values(key)
        if key.dtype == "bool":
            if not key.ndim or self.shape[: key.ndim] != key.shape:
                raise IndexError("boolean index does not match array shape")
            # A mask over leading axes selects all trailing cells per match.
            tail = self.shape[key.ndim :]
            starts = _offsets(
                key.shape, self._strides[: key.ndim], self._offset
            )
            selected = [i for i, keep in zip(starts, key._flat()) if keep]
            if not tail:
                return (len(selected),), selected
            strides = self._strides[key.ndim :]
            return (len(selected), *tail), (
                i for start in selected for i in _offsets(tail, strides, start)
            )
        if key.dtype.startswith(("int", "uint")) and key.ndim >= 1:
            if not self.ndim:
                raise IndexError("cannot index a scalar")
            return _take_offsets(self, key, 0)
        raise IndexError("expected a boolean mask or integer vector")

    def sort(self, axis=-1):
        """Sort this array in place along the chosen axis and return None."""
        from piko.np._reduce import sort

        self[...] = sort(self, axis)

    def __getitem__(self, key):
        """Return a scalar or a view for basic indexing.

        Boolean masks and integer gathers produce copies.
        """
        if _advanced_index(key):
            shape, indices = self._selection(key)
            return _view([self._data[i] for i in indices], shape, self.dtype)
        view = self._slice(key)
        if view.ndim or key is Ellipsis:
            return view
        return (
            view.item()
            if self.dtype.kind in "OmM"
            else self.dtype.type(view.item())
        )

    def __setitem__(self, key, value):
        """Write broadcast values into the selection.

        Overlapping assignments read the original values before writing.
        Changes to a view also affect its source.
        """
        if _advanced_index(key):
            shape, indices = self._selection(key)
        else:
            view = self._slice(key)
            shape, indices = view.shape, view._indices()
        if self.dtype == "object" and not shape:
            self._data[next(iter(indices))] = value
            return
        source = asarray(
            value, dtype=self.dtype if self.dtype.kind in "OmMSU" else None
        )
        # Snapshot before writing so overlapping assignments read old values.
        values = source._broadcast(shape)
        if source.dtype == self.dtype:
            values = list(values)
        else:
            values = list(map(_cast(self.dtype), values))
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
        """Flip Boolean values or complement integer bits elementwise."""
        op = operator.not_ if self.dtype == "bool" else operator.invert
        return _result(map(op, self._flat()), self.shape, self.dtype)

    def __neg__(self):
        """Negate each element, retaining the array dtype."""
        return _result(map(operator.neg, self._flat()), self.shape, self.dtype)

    def __abs__(self):
        """Return absolute values, using real magnitudes for complex input."""
        target = {"complex64": "float32", "complex128": "float64"}.get(
            self.dtype, self.dtype
        )
        return _result(map(abs, self._flat()), self.shape, target)

    def __matmul__(self, other):
        """Multiply this vector or matrix by the right operand."""
        from piko.np._ops import matmul

        return matmul(self, other)

    def __rmatmul__(self, other):
        """Multiply the left operand by this vector or matrix."""
        from piko.np._ops import matmul

        return matmul(other, self)

    def sum(self, axis=None, *, keepdims=False, dtype=None, out=None):
        """Sum values over the selected axes or the entire array by default.

        Use keepdims=True to retain the reduced axes with length one.
        """
        from piko.np._reduce import sum

        return _write_out(sum(self, axis, dtype=dtype, keepdims=keepdims), out)

    def mean(self, axis=None, *, keepdims=False, dtype=None, out=None):
        """Average unmasked values over the selected axes."""
        from piko.np._reduce import mean

        return _write_out(
            mean(self, axis, dtype=dtype, keepdims=keepdims), out
        )

    def min(self, axis=None, *, keepdims=False, out=None):
        """Return the minimum over the selected axes, propagating NaNs."""
        from piko.np._reduce import min

        return _write_out(min(self, axis, keepdims=keepdims), out)

    def max(self, axis=None, *, keepdims=False, out=None):
        """Return the maximum over the selected axes, propagating NaNs."""
        from piko.np._reduce import max

        return _write_out(max(self, axis, keepdims=keepdims), out)

    def std(self, axis=None, ddof=0, *, keepdims=False):
        """Compute the standard deviation over the selected axes.

        The divisor is the observation count minus ddof. The default ddof=0
        gives the population standard deviation.
        """
        from piko.np._reduce import std

        return std(self, axis, ddof=ddof, keepdims=keepdims)

    def var(self, axis=None, ddof=0, *, keepdims=False):
        """Compute the variance over the selected axes.

        The divisor is the observation count minus ddof. The default ddof=0
        gives the population variance.
        """
        from piko.np._reduce import var

        return var(self, axis, ddof=ddof, keepdims=keepdims)


def shape(a):
    """Return the axis lengths of the input as a tuple."""
    return asarray(a).shape


def copy(a):
    """Copy the input into independent array storage, discarding any mask."""
    return asarray(a).copy()
