---
hide:
  - navigation
---

# Use the browser notebook

The [interactive notebook](https://jaheba.github.io/piko/notebook/) runs Piko
in Monty directly in your browser. Edit and run the Python cells to explore
dataframe operations on historical stock prices or scatter-plot Iris petal
measurements by species.

## Explore flight delays

Open [the flights demo](https://jaheba.github.io/piko/notebook/?notebook=flights)
and choose **Run all**. The first cell reads the first 5,000 flights from
[Mosaic’s public Parquet sample](https://idl.uw.edu/mosaic/examples/flights-200k.html).
In the last cell, choose **1,000+ mi** and **From 6 pm**, then move the
delay threshold from 15 to 30 minutes. The chart shows the percentage of
flights that arrived at least that many minutes late for each departure
hour. Hover over a bar or open **View chart data** to check how many flights
it represents. Some hours have very few departures.

Controls rerun only their own cell. Keep data loading in an earlier cell
to reuse the results when you adjust a filter. **Reset** restores the
defaults. Try these controls in a new cell after running the demo.

```python
from notebook_controls import metric, select, slider

column = select("Rank by", ["delay", "distance"])
rows = slider("Rows", 5, 30, 10, 5)
metric("Maximum", flights[column].max())
flights.sort(column, descending=True).head(rows)
```

## Kernel limits and memory

Each cell has a 10-second execution limit. **WASM** shows the memory
allocated by the Monty WebAssembly worker, including runtime overhead and
space available for reuse. It can exceed the separate 32 MB limit on live
Python allocations. **Restart kernel** releases the worker and clears
Python variables and outputs.

## Explore the Iris dataset

Add a Python cell and run this query to compare the longest petals in each
species. Leave the dataframe as the last expression to see a typed table.

```python
import piko as pk

iris = pk.read_csv("data/iris.csv")
iris.group_by("species").agg(
    longest_cm=pk.col("petal_length_cm").max()
).sort("longest_cm", descending=True)
```

You should see Iris-virginica first, with a petal length of 6.9 cm.

## Download data on demand

Open `fetch.ipynb` under **Files** or run this cell to load a public CSV.
The notebook provides a Python module called `js` that calls the browser’s
Fetch API.

```python
import js
import piko as pk

url = "https://raw.githubusercontent.com/jaheba/piko/main/examples/data/orders.csv"
response = await js.fetch(url)
if not response.ok:
    raise RuntimeError(f"HTTP {response.status} {response.statusText}")

orders = pk.read_csv(await response.bytes())
orders.head()
```

Use `orders` in later cells to explore the data without another request.
Rerun the download cell to refresh it. The download stays in kernel memory
and does not create a workspace file.

Read each response body once. Use `await response.text()` for text,
`await response.json()` for Python values, or `await response.bytes()`
for binary data. `await response.arrayBuffer()` also returns Python bytes.

`js.fetch(url)` makes an HTTP or HTTPS GET request without browser credentials.
The server must allow the notebook origin through CORS for cross-origin reads.
Downloads time out after 30 seconds and are limited to 32 MB. Leave room in
the kernel’s 32 MB memory budget for the parsed dataframe too.

Imported notebooks ask before requesting a URL on a new origin. Requests
follow redirects automatically. Only allow requests you trust, since a URL
can include data from your files.

## Scan remote Parquet

The notebook includes `piko.parquet`. Open `parquet.ipynb` or run this
example to read two IDs from a three-column file.

```python
import js
import piko as pk

url = "https://raw.githubusercontent.com/jaheba/piko/main/tests/compat/pyarrow_v2.parquet"
source = js.open_url(url)
query = pk.scan_parquet(source).select("id").head(2)
query.collect()
```

`js.open_url(url)` creates a seekable binary stream. Building the plan sends
no requests. Each collection checks the file size with HTTP HEAD, then
reads the file signature, footer and required column chunks with byte
range requests. You can also use `pk.read_parquet(source, columns=["id"])`.
The browser waits for each request while Python is suspended, so these
calls use normal Python file operations without `await`.

Use a stable URL that permits browser access, returns `Content-Length` on
HEAD and responds to range requests with HTTP 206. If the server sends the
whole file, the notebook cancels the response and reports an error. The
file can exceed the kernel’s memory budget, but individual chunks, decoded
data and results must fit. Even a small preview can read a full column
chunk from the first row group.

## Work with your own files

Select a file under **Files** to open it in the main pane. You can inspect
the bundled Python source in read-only mode. Returning to the same notebook
keeps its outputs.

Open a `.ipynb` file to edit and run its Python cells. Use
**Add files** to import Jupyter notebooks or UTF-8 data files from your device.
Cells that return a DataFrame or Series display a typed table preview.
Imports stay in the current browser and are available after a reload when
browser storage is enabled. Imported notebooks run only when you choose to
run them.

Use **Download .ipynb** to save the current notebook. An edited notebook
includes the current cells and omits execution outputs. Data files are separate.
Open a data or Python source file and choose **Download** to save it.

Use **Restore original** to replace the current edits with the notebook’s
bundled or imported cells and restart its kernel.

Open a file under `data/` to edit it or copy its path. Edits are saved in the
browser and cells read the updated contents the next time they run. Read CSV
files with `pk.read_csv("data/iris.csv")` after `import piko as pk`.

## Dataset credits

The notebook uses an adapted version of Michael Brown’s
[Dow Jones Index dataset](https://archive.ics.uci.edu/dataset/312/dow%2Bjones%2Bindex)
from the UCI Machine Learning Repository, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The Iris notebook uses R. A. Fisher’s [Iris dataset](https://doi.org/10.24432/C56C76)
from the UCI Machine Learning Repository, licensed under CC BY 4.0. The bundled
CSV adds headers to the `bezdekIris.data` file and omits the trailing blank line.
