"""Fixed-point column types. Avoid arithmetic under the process decimal context."""

from decimal import Decimal as DecimalValue
from functools import lru_cache


def Decimal(precision: int = 38, scale: int = 0) -> str:
    """Return a base-ten fixed-point dtype with the given precision and scale."""
    if (
        type(precision) is not int
        or type(scale) is not int
        or not (1 <= precision <= 76 and 0 <= scale <= precision)
    ):
        raise ValueError(
            "Decimal requires 1 to 76 digits and scale between zero and precision"
        )
    return f"Decimal({precision},{scale})"


@lru_cache(maxsize=128)
def _decimal_spec(dtype):
    precision, scale = dtype[8:-1].split(",")
    p, s = int(precision), int(scale)
    if Decimal(p, s) != dtype:
        raise ValueError("invalid Decimal dtype")
    return p, s


def _infer_decimal(values):
    whole = scale = 0
    for value in values:
        if value is None:
            continue
        if not isinstance(value, DecimalValue):
            raise TypeError("expected Decimal values")
        if not value.is_finite():
            raise ValueError("decimal columns require finite values")
        parts = value.as_tuple()
        scale = max(scale, -parts.exponent)
        if value != 0:
            whole = max(whole, len(parts.digits) + parts.exponent)
    return Decimal(max(38, whole + scale), scale)


def _decimal_integer(value, precision, scale):
    if not isinstance(value, DecimalValue):
        raise TypeError("expected a Decimal")
    if not value.is_finite():
        raise ValueError("decimal columns require finite values")
    parts = value.as_tuple()
    shift = parts.exponent + scale
    digits = parts.digits
    if not any(digits):
        return 0
    if len(digits) + shift > precision:
        raise OverflowError("decimal value exceeds declared precision")
    if shift < 0:
        if any(digits[shift:]):
            raise ValueError(
                "decimal value would lose precision at declared scale"
            )
        digits = digits[:shift]
        shift = 0
    result = 0
    for digit in digits:
        result = result * 10 + digit
    result *= 10**shift
    return -result if parts.sign else result


def _decimal_value(number, scale):
    # String construction is exact even under a lower-precision context.
    return DecimalValue(f"{number}e-{scale}")


def _fixed(value, dtype):
    precision, scale = _decimal_spec(dtype)
    if isinstance(value, str) or type(value) is int:
        value = DecimalValue(value)
    if isinstance(value, DecimalValue):
        parts = value.as_tuple()
        if parts.exponent == -scale and len(parts.digits) <= precision:
            return value
    return _decimal_value(_decimal_integer(value, precision, scale), scale)
