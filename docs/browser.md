---
hide:
  - navigation
---

# Use the browser notebook

The [interactive notebook](https://jaheba.github.io/piko/notebook/) runs Piko
in Monty directly in your browser. Edit and run the Python cells to explore
dataframe operations on historical stock prices or scatter-plot Iris petal
measurements by species.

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

## Work with your own files

Open a `.ipynb` file under **Files** to edit and run its Python cells. Use
**Add files** to import Jupyter notebooks or UTF-8 data files from your device.
Cells that return a DataFrame or Series display a typed table preview.
Imports stay in the current browser and are available after a reload when
browser storage is enabled. Imported notebooks run only when you choose to
run them.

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
