"""Calendar intervals and alignment for temporal expressions and windows."""

import re
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

from piko._schema import _INTEGERS

_DAY = 86_400_000_000
_EPOCH = date(1970, 1, 1)
_UTC = timezone.utc  # noqa: UP017 - Monty 1.7 lacks datetime.UTC.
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


def _temporal_number(value, dtype):
    if dtype == "Date":
        return (value - _EPOCH).days
    if dtype == "Datetime":
        tz = None if value.tzinfo is None else _UTC
        value -= _midnight(_EPOCH, tz)
    return _micros(value)


def _from_temporal_number(number, dtype):
    if dtype == "Date":
        return _EPOCH + timedelta(days=number)
    duration = timedelta(microseconds=number)
    return duration if dtype == "Duration" else _midnight(_EPOCH) + duration


_ISO_DAY = (
    r"[0-9]{4}(?:-[0-9]{2}-[0-9]{2}|[0-9]{4}"
    r"|-W[0-9]{2}(?:-[1-7])?|W[0-9]{2}[1-7]?)"
)
_ISO_CLOCK = (
    r"(?:[0-9]{2}|[0-9]{4}|[0-9]{2}:[0-9]{2}"
    r"|(?:[0-9]{6}|[0-9]{2}:[0-9]{2}:[0-9]{2})(?:[.,][0-9]+)?)"
)
_ISO_TIMESTAMP = re.compile(
    rf"({_ISO_DAY})(?:[\s\S]({_ISO_CLOCK})(Z|[+-]{_ISO_CLOCK})?)?"
)


def _iso_day(text):
    basic = text.replace("-", "")
    year = int(basic[:4])
    if basic[4] != "W":
        return date(year, int(basic[4:6]), int(basic[6:]))

    # January 4 belongs to ISO week one and December 28 to the final week.
    january_fourth = date(year, 1, 4)
    monday = january_fourth - timedelta(days=january_fourth.weekday())
    week = int(basic[5:7])
    if not 1 <= week <= 1 + (date(year, 12, 28) - monday).days // 7:
        raise ValueError(f"invalid ISO week {text!r}")
    weekday = int(basic[7:] or "1")
    try:
        return monday + timedelta(days=7 * (week - 1) + weekday - 1)
    except OverflowError as error:
        raise ValueError(f"ISO week date out of range {text!r}") from error


def _iso_clock(text):
    basic, _, fraction = text.replace(":", "").replace(",", ".").partition(".")
    return (
        int(basic[:2]),
        int(basic[2:4] or "0"),
        int(basic[4:6] or "0"),
        int(fraction[:6].ljust(6, "0")),
    )


@lru_cache(maxsize=256)
def _parse_iso_temporal(text, dtype):
    # A common grammar keeps calendar dates, week dates and basic timestamps
    # portable. A string of digits may be a compact date, never an epoch.
    match = _ISO_TIMESTAMP.fullmatch(text)
    if match is None or (text.isdigit() and len(text) != 8):
        raise ValueError(f"invalid ISO date {text!r}")
    calendar, clock, offset = match.groups()
    day = _iso_day(calendar)
    if dtype == "Date":
        if clock is not None:
            raise ValueError(f"unexpected time in ISO date {text!r}")
        return day

    zone = None
    if offset == "Z":
        zone = _UTC
    elif offset:
        hours, minutes, seconds, _ = _iso_clock(offset[1:])
        if hours > 23 or minutes > 59 or seconds > 59:
            raise ValueError(f"invalid ISO timezone offset {offset!r}")
        # Check the full fraction before the clock parser truncates to microseconds.
        if offset.replace(",", ".").partition(".")[2].strip("0"):
            raise ValueError("ISO timezone offsets require whole seconds")
        delta = timedelta(hours=hours, minutes=minutes, seconds=seconds)
        zone = timezone(-delta if offset[0] == "-" else delta)
    return datetime(
        day.year, day.month, day.day, *_iso_clock(clock or "00"), tzinfo=zone
    )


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
        if dtype in _INTEGERS:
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


def _check_axis(values, dtype):
    previous = None
    tz = None
    for value in values:
        if value is None:
            raise ValueError("window indices cannot contain nulls")
        if dtype == "Datetime":
            current_tz = _timezone(value)
            if previous is not None and current_tz != tz:
                raise ValueError(
                    "window indices must share a UTC offset within each group"
                )
            tz = current_tz
        if previous is not None and value < previous:
            raise ValueError("window indices must be sorted within each group")
        previous = value


def _window_interval(value, dtype, *, positive=False, stride=False):
    interval = _Interval(value).validate(
        dtype, positive=positive, stride=stride
    )
    if dtype == "Date" and interval.micros % _DAY:
        raise ValueError("Date windows require whole-day intervals")
    return interval


def _window_bounds(closed):
    from bisect import bisect_left, bisect_right

    if closed not in ("left", "right", "both", "none"):
        raise ValueError(f"unknown closed interval {closed!r}")
    lower = bisect_left if closed in ("left", "both") else bisect_right
    upper = bisect_right if closed in ("right", "both") else bisect_left
    return lower, upper


def _dynamic_plan(dtype, every, period, offset, closed, label, start_by):
    stride = _window_interval(every, dtype, positive=True, stride=True)
    length = (
        stride
        if period is None
        else _window_interval(period, dtype, positive=True)
    )
    offset = (
        _window_interval("0i" if dtype in _INTEGERS else "0us", dtype)
        if offset is None
        else _window_interval(offset, dtype)
    )
    lower_bound, upper_bound = _window_bounds(closed)
    if label not in ("left", "right", "datapoint"):
        raise ValueError(f"unknown window label {label!r}")
    if start_by not in ("window", "datapoint", *_WEEKDAYS):
        raise ValueError(f"unknown window start {start_by!r}")
    if start_by in _WEEKDAYS and stride.units != {"week"}:
        raise ValueError("a weekday start requires a weekly every interval")

    def windows(values):
        first, last = values[0], values[-1]
        step = 0
        if start_by == "datapoint":
            anchor = first
        else:
            if start_by == "window":
                start = stride.truncate(first)
            else:
                start = first - timedelta(days=first.weekday())
                if dtype == "Datetime":
                    start = _midnight(start, first.tzinfo)
                start += timedelta(days=_WEEKDAYS.index(start_by))
            anchor = offset.shift(start)
            # An open lower endpoint at the first observation needs the preceding bucket.
            if anchor > first or (
                anchor == first and closed in ("right", "none")
            ):
                step = min(0, stride.steps_to(anchor, first))
                candidate = stride.shift(anchor, step)
                if candidate > first or (
                    candidate == first and closed in ("right", "none")
                ):
                    step -= 1

        result = []
        lower = stride.shift(anchor, step)
        while lower <= last:
            upper = length.shift(lower)
            start = lower_bound(values, lower)
            stop = upper_bound(values, upper)
            step += 1
            if start < stop:
                key = (
                    lower
                    if label == "left"
                    else upper
                    if label == "right"
                    else values[start]
                )
                result.append((key, lower, upper, start, stop))
            else:
                if start == len(values):
                    break
                # Jump across a sparse gap. Undo the fixed part before the month part.
                threshold = values[start]
                if length.indices:
                    threshold -= length.indices
                if length.micros:
                    threshold -= timedelta(microseconds=length.micros)
                if length.months:
                    threshold = _move_months(threshold, -length.months)
                step = max(step, stride.steps_to(anchor, threshold))
            lower = stride.shift(anchor, step)
        return result

    return windows


def _rolling_plan(dtype, period, offset, closed):
    length = _window_interval(period, dtype, positive=True)
    if offset is not None:
        offset = _window_interval(offset, dtype)
    lower_bound, upper_bound = _window_bounds(closed)
    trailing = offset is None or (
        offset.indices == -length.indices
        and offset.months == -length.months
        and offset.micros == -length.micros
    )

    def windows(values):
        def bounds(key):
            if trailing:
                # A calendar month's inverse can clamp the day, so keep the original end.
                lower, upper = length.shift(key, -1), key
            else:
                lower = offset.shift(key)
                upper = length.shift(lower)
            return (
                key,
                lower,
                upper,
                lower_bound(values, lower),
                upper_bound(values, upper),
            )

        # The caller consumes one window at a time. map is lazy on Monty too.
        return map(bounds, values)

    return windows


def _upsample_indices(values, interval):
    """Match the regular grid to original rows, including duplicate observations."""
    if not values:
        return []
    first, last = values[0], values[-1]
    result = []
    row = 0
    for step in range(interval.steps_to(first, last) + 1):
        key = interval.shift(first, step)
        if key > last:
            break
        while row < len(values) and values[row] < key:
            row += 1
        if row == len(values) or values[row] != key:
            result.append((key, None))
        else:
            while row < len(values) and values[row] == key:
                result.append((key, row))
                row += 1
    return result
