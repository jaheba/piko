# Piko

Piko is a zero-dependency pure-Python dataframe library with a
[Polars](https://docs.pola.rs/)-style API. Use it to filter, join, and
aggregate tabular data in Python or in the [Monty](https://github.com/pydantic/monty)
sandbox.

The [interactive notebook](https://jaheba.github.io/piko/notebook/) runs Piko
in Monty directly in your browser. Edit and run the Python cells to explore
dataframe operations on historical stock prices or scatter-plot Iris petal
measurements by species.
Open a `.ipynb` file under **Files** to edit and run its Python cells. Use
**Add files** to import Jupyter notebooks or UTF-8 data files from your device.
Imports stay in the current browser and are available after a reload when
browser storage is enabled. Imported notebooks run only when you choose to
run them.

Use **Restore original** to replace the current edits with the notebook’s
bundled or imported cells and restart its kernel.

Select a file under `data/` to preview it or copy its path. Read CSV files in a
cell with `pk.read_csv("data/iris.csv")` after `import piko as pk`.

- [Usage guide](usage.md) for running Piko on CPython and in Monty.
- [API reference](api.md) for supported types, expressions, and dataframe methods.

The notebook uses an adapted version of Michael Brown’s
[Dow Jones Index dataset](https://archive.ics.uci.edu/dataset/312/dow%2Bjones%2Bindex)
from the UCI Machine Learning Repository, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The Iris notebook uses R. A. Fisher’s [Iris dataset](https://doi.org/10.24432/C56C76)
from the UCI Machine Learning Repository, licensed under CC BY 4.0. The bundled
CSV adds headers to the `bezdekIris.data` file and omits the trailing blank line.
