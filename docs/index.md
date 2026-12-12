<div class="intro" markdown>
<div markdown>
<p class="plate">Python library &nbsp; / &nbsp; CPython + Monty</p>

# Dataframes in pure Python

Filter, join and summarize small tables with a subset of the
[Polars](https://docs.pola.rs/) API. Piko runs on Python 3.14+ and in
[Monty](https://github.com/pydantic/monty) with no runtime dependencies.

[Get started →](usage.md){ .button .primary }
</div>

<figure class="orbits">
--8<-- "orbits.svg"
  <figcaption>Fig. 01 &nbsp; / &nbsp; Files sent by satellites A and B</figcaption>
</figure>
</div>

<div class="lesson" markdown>

<div class="plate">Example 01 &nbsp; / &nbsp; Grouping rows</div>

## Which satellite sent more data?

Each row is one file from satellite A or B. Switch between **File count** and
**Total MB** to see how Piko summarizes the same eight rows.

<div class="controls" role="group" aria-label="Compare satellites by">
  <div class="keybank">
    <button aria-pressed="false" data-key="count">File count</button>
    <button aria-pressed="true" data-key="size">Total MB</button>
  </div>
</div>

<div class="editor" markdown>
<div class="input-data">
  <div class="bar">Input / 8 files</div>
  <table aria-label="Files sent by each satellite">
    <thead><tr><th>satellite</th><th>mb</th></tr></thead>
    <tbody>
      <tr><td>A</td><td>2</td></tr>
      <tr><td>B</td><td>8</td></tr>
      <tr><td>A</td><td>3</td></tr>
      <tr><td>A</td><td>1</td></tr>
      <tr><td>B</td><td>6</td></tr>
      <tr><td>A</td><td>2</td></tr>
      <tr><td>B</td><td>7</td></tr>
      <tr><td>A</td><td>4</td></tr>
    </tbody>
  </table>
</div>

<div class="query" markdown>
<div class="bar">Python / Piko</div>

```python hl_lines="9"
import piko as pk

files = pk.DataFrame({
    "satellite": list("ABAABABA"),
    "mb": [2, 8, 3, 1, 6, 2, 7, 4],
})

files.group_by("satellite").agg(
    total_mb=pk.col("mb").sum()
).sort("satellite")
```
</div>
<div class="answer" aria-live="polite" aria-atomic="true">
  <div class="bar">Result / 2 satellites</div>
  <table aria-label="Summary by satellite">
    <thead><tr><th>satellite</th><th id="measure">total_mb</th></tr></thead>
    <tbody>
      <tr><td>A</td><td>12</td></tr>
      <tr><td>B</td><td>21</td></tr>
    </tbody>
  </table>
  <div class="finding" data-key-result="size">
    <strong>B sent 9 MB more.</strong>
    <p><code>.sum()</code> adds the file sizes for each satellite. B’s three files add up to 21 MB, while A’s five total 12 MB.</p>
  </div>
  <div class="finding" data-key-result="count" hidden>
    <strong>A sent 2 more files.</strong>
    <p><code>pk.len()</code> counts the rows in each group. A sent five files and B sent three. Switch to <b>Total MB</b> to compare their sizes.</p>
  </div>
</div>
</div>
</div>

<div class="chapters" markdown>

- **[Recipes →](recipes.md)**

    Keep leading zeros in IDs, find unmatched records, or compare each row with its group.

- **[Browser guide →](browser.md)**

    Explore flight delays with a live Parquet file, charts and filters.

- **[API reference →](api.md)**

    Look up method signatures, supported types and differences from Polars.

</div>
