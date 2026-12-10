"""Calendar intervals and alignment for temporal expressions and windows."""

import re
from datetime import date, datetime, timedelta, timezone

_DAY = 86_400_000_000
_EPOCH = date(1970, 1, 1)
_MONDAY = date(1970, 1, 5)
_WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
_MICROSECONDS = {
    "us": 1,
    "ms": 1_000,
    "s": 1_000_000,
    "m": 60_000_000,
    "h": 3_600_000_000,
    "d": _DAY,
    "w": 7 * _DAY,
}
_MONTHS = {"mo": 1, "q": 3, "y": 12}


def _micros(duration: timedelta) -> int:
    return (
        duration.days * _DAY
        + duration.seconds * 1_000_000
        + duration.microseconds
    )


def _midnight(value: date, tz=None) -> datetime:
    return datetime(value.year, value.month, value.day, tzinfo=tz)


def _month_number(value: date) -> int:
    return (value.year - 1970) * 12 + value.month - 1


def _move_months(value: date, months: int) -> date:
    year, month = divmod(_month_number(value) + months, 12)
    year += 1970
    month += 1
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    month_length = (
        31,
        29 if leap else 28,
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    )[month - 1]
    day = min(value.day, month_length)
    if not isinstance(value, datetime):
        return date(year, month, day)
    return datetime(
        year,
        month,
        day,
        value.hour,
        value.minute,
        value.second,
        value.microsecond,
        tzinfo=value.tzinfo,
    )


def _timezone(value: datetime):
    tz = value.tzinfo
    if tz is not None and not isinstance(tz, timezone):
        raise TypeError(
            "calendar windows require naive datetimes or a fixed UTC offset"
        )
    return tz


class _Interval:
    def __init__(self, value: str | timedelta) -> None:
        self.months = self.micros = self.indices = 0
        self.units = set()
        if isinstance(value, timedelta):
            self.micros = _micros(value)
            self.units.add("fixed")
            return
        if not isinstance(value, str):
            raise TypeError("interval must be a duration string or timedelta")
        sign = -1 if value.startswith("-") else 1
        text = value[1:] if sign < 0 else value
        parts = re.findall(r"([0-9]+)(ns|us|ms|mo|[smhdwqyi])", text)
        if (
            not parts
            or "".join(amount + unit for amount, unit in parts) != text
        ):
            raise ValueError(f"invalid interval {value!r}")
        for amount, unit in parts:
            count = sign * int(amount)
            if unit == "i":
                self.indices += count
                self.units.add("index")
            elif unit in _MONTHS:
                self.months += count * _MONTHS[unit]
                self.units.add("month")
            elif unit == "ns":
                if count % 1_000:
                    raise ValueError(
                        "interval precision must be a whole microsecond"
                    )
                self.micros += count // 1_000
                self.units.add("fixed")
            else:
                self.micros += count * _MICROSECONDS[unit]
                self.units.add("week" if unit == "w" else "fixed")

    def validate(self, dtype: str, *, positive=False, stride=False):
        if positive and max(self.months, self.micros, self.indices) <= 0:
            raise ValueError("window duration must be positive")
        if dtype == "Int64":
            if self.units != {"index"}:
                raise ValueError(
                    "integer window indices require an interval such as '2i'"
                )
        elif "index" in self.units:
            raise ValueError("temporal windows require a time duration")
        if stride and len(self.units) > 1:
            raise ValueError(
                "bucket widths cannot mix week, month, and fixed units"
            )
        return self

    def shift(self, value, steps=1):
        if self.indices:
            return value + self.indices * steps
        if self.months:
            value = _move_months(value, self.months * steps)
        if self.micros:
            value += timedelta(microseconds=self.micros * steps)
        return value

    def steps_to(self, start, end):
        """Estimate the last stride at or before end from the shared anchor."""
        if self.indices:
            return (end - start) // self.indices
        if self.months:
            return (_month_number(end) - _month_number(start)) // self.months
        return _micros(end - start) // self.micros

    def truncate(self, value):
        if self.indices:
            return (value // self.indices) * self.indices
        base = _MONDAY if self.units == {"week"} else _EPOCH
        temporal = isinstance(value, datetime)
        if temporal:
            base = _midnight(base, _timezone(value))
        elif self.micros % _DAY:
            # Flooring midnight to a sub-day bucket can cross into the previous date.
            moment = _midnight(value)
            return self.truncate(moment).date()
        return self.shift(base, self.steps_to(base, value))


def _truncate_values(dtype, values, every):
    interval = _Interval(every).validate(dtype, positive=True, stride=True)
    return dtype, [
        interval.truncate(value) if value is not None else None
        for value in values
    ]
