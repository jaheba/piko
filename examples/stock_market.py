"""Find the largest weekly open-to-close gains in historical Dow Jones data."""

from pathlib import Path

import piko as pk

source = Path(__file__).parent / "data" / "dow_jones_2011.csv"
frame = pk.read_csv(source)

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
