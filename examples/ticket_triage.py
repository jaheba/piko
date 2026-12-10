"""Triage the latest open tickets from separate batches."""

import piko as pk


def triage_tickets(batches: list[pk.DataFrame]) -> pk.DataFrame:
    """Rank the latest state of each ticket, breaking ties by batch order."""
    latest = (
        pk.concat(batches)
        .sort("updated_hour", maintain_order=True)
        .unique("ticket", keep="last", maintain_order=True)
    )
    return (
        latest.filter(pk.col("status").eq("open") & pk.col("age_hours").ge(24))
        .sort("severity", "age_hours", descending=True)
        .head(3)
        .select("ticket", "severity", "age_hours")
    )


result = triage_tickets(
    [
        pk.DataFrame(
            {
                "ticket": ["T1", "T2", "T3", "T4"],
                "status": ["open", "open", "open", "open"],
                "severity": [5, 4, 5, 5],
                "age_hours": [48, 30, 60, 2],
                "updated_hour": [1, 8, 2, 7],
            }
        ),
        pk.DataFrame(
            {
                "ticket": ["T3", "T5", "T2", "T1"],
                "status": ["closed", "open", "closed", "open"],
                "severity": [5, 4, 5, 2],
                "age_hours": [60, 36, 30, 48],
                "updated_hour": [9, 8, 6, 1],
            }
        ),
    ]
)

if __name__ == "__main__":
    print(result)
