---
hide:
  - navigation
  - toc
---

<div class="intro" markdown>

<div markdown>

<p class="plate">Piko &nbsp; / &nbsp; Python library</p>

# Dataframes in pure Python

Filter, join, and summarize small tables with a subset of the
[Polars](https://docs.pola.rs/) eager and lazy APIs. Piko runs on Python 3.14+
and in [Monty](https://github.com/pydantic/monty) with no runtime dependencies.

[Get started](usage.md){ .md-button .md-button--primary }
[Open notebook](https://jaheba.github.io/piko/notebook/){ .md-button }

</div>

<figure class="orbits">
--8<-- "orbits.svg"
  <figcaption>
    Fig. 01 / Satellite observations
    <button class="orbit-toggle" type="button" hidden></button>
  </figcaption>
</figure>
</div>

<div class="example" markdown>

<div markdown>

## Count observations by track

Each marker in Fig. 01 represents one observation. Group the eight readings
by track, count the rows in each group, then sort by track name.

| track | observations |
| :--- | ---: |
| A | 5 |
| B | 3 |

</div>

```python
import piko as pk

readings = pk.DataFrame({
    "track": list("ABAABABA"),
})

readings.group_by("track").agg(
    observations=pk.len()
).sort("track")
```

</div>

<div class="grid cards" markdown>

-   **[Recipes](recipes.md)**

    Keep leading zeros in IDs, find unmatched records, or compare each row with its group.

-   **[Browser guide](browser.md)**

    Run a query on Iris measurements or bring your own CSV to the notebook.

-   **[API reference](api.md)**

    Look up method signatures, supported types, and differences from Polars.
    See the [lazy execution roadmap](lazy-roadmap.md) for benchmarks and planned optimizations.

</div>
