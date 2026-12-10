export const notebooks = [
  {
    id: 'stock-market',
    icon: 'chart',
    title: 'Stock market movers',
    topic: 'Read CSV & rank',
    description: 'Rank weekly gains across 30 historical Dow Jones stocks, then chart the top mover’s closing prices.',
    cells: [
      {
        title: 'Load weekly stock prices',
        code: `from csv import DictReader
from pathlib import Path

import piko as pk

# Michael Brown's Dow Jones Index (2013), adapted to ISO dates and cents.
# https://doi.org/10.24432/C5788V
# CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/
csv_text = Path("dow_jones_2011.csv").read_text()
weeks = list(DictReader(csv_text.splitlines()))
quotes = pk.DataFrame({
    "ticker": [week["ticker"] for week in weeks],
    "week_ending": [week["week_ending"] for week in weeks],
    "open_cents": [int(week["open_cents"]) for week in weeks],
    "close_cents": [int(week["close_cents"]) for week in weeks],
    "volume": [int(week["volume"]) for week in weeks],
})
quotes`,
      },
      {
        title: 'Rank the largest weekly gains',
        code: `open_price = pk.col("open_cents")
gain_pct = (pk.col("close_cents") - open_price) * 100 / open_price
gainers = (
    quotes.select(
        "ticker", "week_ending", "open_cents", "close_cents",
        gain_pct.alias("gain_pct"), "volume",
    )
    .sort("gain_pct", "week_ending", "ticker", descending=[True, False, False])
    .head(5)
)
gainers`,
      },
      {
        title: 'Plot the top mover’s closing prices',
        code: `from notebook_plot import plot

ticker = gainers["ticker"].to_list()[0]
closing_prices = (
    quotes.filter(pk.col("ticker").eq(ticker))
    .sort("week_ending")
    .select("week_ending", (pk.col("close_cents") / 100).alias("close_usd"))
)
plot(closing_prices, x="week_ending", y="close_usd", kind="line",
     title=f"{ticker} weekly closing price (USD)")`,
      },
    ],
  },
  {
    id: 'iris',
    icon: 'scatter',
    title: 'Iris flowers',
    topic: 'Scatter plot by species',
    description: 'Compare petal length and width across 150 flowers from three species.',
    cells: [
      {
        title: 'Load iris measurements',
        code: `from csv import DictReader
from pathlib import Path

import piko as pk

# R. A. Fisher, Iris (1936), UCI Machine Learning Repository.
# https://doi.org/10.24432/C56C76
# CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/
rows = list(DictReader(Path("iris.csv").read_text().splitlines()))
iris = pk.DataFrame({
    "sepal_length_cm": [float(row["sepal_length_cm"]) for row in rows],
    "sepal_width_cm": [float(row["sepal_width_cm"]) for row in rows],
    "petal_length_cm": [float(row["petal_length_cm"]) for row in rows],
    "petal_width_cm": [float(row["petal_width_cm"]) for row in rows],
    "species": [row["species"] for row in rows],
})
iris.head(5)`,
      },
      {
        title: 'Plot petal measurements by species',
        code: `from notebook_plot import plot

plot(
    iris, x="petal_length_cm", y="petal_width_cm", color="species",
    kind="scatter", title="Iris petal measurements",
)`,
      },
    ],
  },
  {
    id: 'sales',
    icon: 'chart',
    title: 'Sales by region',
    topic: 'Filter & aggregate',
    description: 'Which regions brought in the most revenue? Filter paid orders and total them by region.',
    cells: [
      {
        title: 'Load sample orders',
        code: `import piko as pk

orders = pk.DataFrame({
    "region": ["Europe", "Americas", "Europe", "Asia Pacific", "Americas", "Europe", "Asia Pacific"],
    "status": ["paid", "paid", "refunded", "paid", "paid", "paid", "refunded"],
    "amount": [125, 210, 80, 145, 95, 190, 60],
})
orders`,
      },
      {
        title: 'Calculate revenue by region',
        code: `revenue = (
    orders.filter(pk.col("status").eq("paid"))
    .group_by("region")
    .agg(revenue=pk.col("amount").sum(), orders=pk.len())
    .sort("revenue", descending=True)
)
revenue`,
      },
      {
        title: 'Plot revenue by region',
        code: `from notebook_plot import plot

plot(revenue, x="region", y="revenue", title="Revenue by region")`,
      },
    ],
  },
  {
    id: 'invoices',
    icon: 'receipt',
    title: 'Invoice reconciliation',
    topic: 'Join & compare',
    description: 'Match invoices to payments and flag missing or incorrect charges.',
    cells: [
      {
        title: 'Load invoices and payments',
        code: `import piko as pk

invoices = pk.DataFrame({"invoice": ["A", "B", "C", "D"], "expected_cents": [1200, 1000, 900, 400]})
payments = pk.DataFrame({"invoice": ["A", "B", "C"], "charged_cents": [1200, 1250, 800]})
invoices`,
      },
      {
        title: 'Find invoices that need review',
        code: `review = (
    invoices.join(payments, on="invoice", how="left", validate="1:1")
    .with_columns(delta_cents=pk.col("charged_cents") - pk.col("expected_cents"))
    .filter(pk.col("charged_cents").is_null() | pk.col("delta_cents").ne(0))
)
review`,
      },
    ],
  },
  {
    id: 'models',
    icon: 'spark',
    title: 'Model evaluations',
    topic: 'Group & rank',
    description: 'Compare candidate models by their mean score on the same evaluation cases.',
    cells: [
      {
        title: 'Load evaluation scores',
        code: `import piko as pk

scores = pk.DataFrame({
    "model": ["small", "large", "small", "large"],
    "score": [0.5, 1.0, 1.0, 1.0],
})
scores`,
      },
      {
        title: 'Rank models by mean score',
        code: `ranking = (
    scores.group_by("model")
    .agg(mean_score=pk.col("score").mean(), cases=pk.len())
    .sort("mean_score", descending=True)
)
ranking`,
      },
    ],
  },
]
