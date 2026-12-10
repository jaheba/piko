"""Find the largest weekly open-to-close gains in historical Dow Jones data."""

from csv import DictReader
from pathlib import Path

import piko as pk

source = Path(__file__).parent / "data" / "dow_jones_2011.csv"
with source.open(encoding="utf-8", newline="") as stream:
    weeks = list(DictReader(stream))

frame = pk.DataFrame(
    {
        "ticker": [week["ticker"] for week in weeks],
        "week_ending": [week["week_ending"] for week in weeks],
        "open_cents": [int(week["open_cents"]) for week in weeks],
        "close_cents": [int(week["close_cents"]) for week in weeks],
        "volume": [int(week["volume"]) for week in weeks],
    }
)

open_price = pk.col("open_cents")
gain_pct = (pk.col("close_cents") - open_price) * 100 / open_price
result = (
    frame.select(
        "ticker",
        "week_ending",
        "open_cents",
        "close_cents",
        gain_pct.alias("gain_pct"),
        "volume",
    )
    .sort("gain_pct", "week_ending", "ticker", descending=[True, False, False])
    .head(5)
)

print(result)
