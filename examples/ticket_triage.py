"""Choose the most severe open tickets that have waited a day."""

import piko as pk

frame = pk.DataFrame(
    {
        "ticket": ["T1", "T2", "T3", "T4", "T5"],
        "status": ["open", "open", "closed", "open", "open"],
        "severity": [2, 4, 5, 5, 4],
        "age_hours": [48, 30, 60, 2, 36],
    }
)

result = (
    frame.filter(pk.col("status").eq("open") & pk.col("age_hours").ge(24))
    .sort("severity", "age_hours", descending=True)
    .head(3)
    .select("ticket", "severity", "age_hours")
    .rows()
)

print(result)
