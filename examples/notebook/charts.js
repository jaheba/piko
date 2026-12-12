import {
  BarController, BarElement, CategoryScale, Chart, Legend, LinearScale,
  LineController, LineElement, PointElement, ScatterController, Tooltip,
} from 'chart.js'

Chart.register(
  BarController, BarElement, CategoryScale, Legend, LinearScale,
  LineController, LineElement, PointElement, ScatterController, Tooltip,
)

function scatterDatasets({ y, labels, values, groups }, color) {
  const series = new Map()
  for (const [index, value] of values.entries()) {
    const group = groups ? groups[index] : y
    if (!series.has(group)) series.set(group, [])
    // Chart.js needs JS numbers. The row index preserves the original values for tooltips.
    series.get(group).push({ x: Number(labels[index]), y: Number(value), index })
  }

  const colors = ['--chart-line', '--chart-series-2', '--chart-series-3']
  const shapes = ['circle', 'triangle', 'rectRot', 'rect', 'crossRot']
  return [...series].map(([group, data], index) => ({
    label: group === null ? 'null' : String(group),
    data,
    backgroundColor: color(colors[index % colors.length]),
    borderWidth: 0,
    pointStyle: shapes[index % shapes.length],
    pointRadius: 4,
  }))
}

export function drawPlot(canvas, plot) {
  const { kind, x, y, labels, values, groups } = plot
  const scatter = kind === 'scatter'
  const styles = getComputedStyle(canvas)
  const color = (property) => () => styles.getPropertyValue(property).trim()
  const lineColor = color('--chart-line')
  const axisColor = color('--muted')
  const gridColor = color('--line')
  return new Chart(canvas, {
    type: kind,
    data: {
      labels: scatter ? undefined : labels,
      datasets: scatter ? scatterDatasets(plot, color) : [{
        label: y,
        // Monty exports integers outside JS's safe range as BigInt. Use
        // numeric coordinates while preserving exact values in the data table.
        data: values.map((value) => value === null ? null : Number(value)),
        backgroundColor: kind === 'bar' ? color('--chart-bar') : lineColor,
        borderColor: lineColor,
        borderWidth: kind === 'line' ? 2 : 0,
        borderRadius: 4,
        maxBarThickness: 64,
        pointRadius: 3,
      }],
    },
    options: {
      animation: false,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: scatter && groups !== null, labels: { color: axisColor, usePointStyle: true } },
        tooltip: {
          backgroundColor: color('--text'),
          titleColor: color('--page'),
          bodyColor: color('--page'),
          multiKeyBackground: color('--text'),
          callbacks: {
            afterLabel: (context) => {
              if (!plot.detail) return ''
              const index = scatter ? context.raw.index : context.dataIndex
              return `${plot.detail}: ${plot.details[index]}`
            },
            label: (context) => {
              if (!scatter) return `${y}: ${values[context.dataIndex]}`
              const { index } = context.raw
              return `${context.dataset.label}: (${labels[index]}, ${values[index]})`
            },
          },
        },
      },
      scales: {
        x: {
          type: scatter ? 'linear' : 'category',
          grace: scatter ? '5%' : undefined,
          title: { display: true, text: x, color: axisColor },
          border: { color: gridColor },
          grid: { display: false },
          ticks: { color: axisColor, maxTicksLimit: 12, maxRotation: 25 },
        },
        y: {
          grace: scatter ? '5%' : undefined,
          title: { display: true, text: y, color: axisColor },
          beginAtZero: kind === 'bar',
          border: { color: gridColor },
          grid: { color: gridColor },
          ticks: { color: axisColor },
        },
      },
    },
  })
}
