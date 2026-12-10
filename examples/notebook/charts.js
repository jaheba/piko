import {
  BarController, BarElement, CategoryScale, Chart, LinearScale,
  LineController, LineElement, PointElement, Tooltip,
} from 'chart.js'

Chart.register(BarController, BarElement, CategoryScale, LinearScale, LineController, LineElement, PointElement, Tooltip)

export function drawPlot(canvas, { kind, x, y, labels, values }) {
  const styles = getComputedStyle(canvas)
  const color = (property) => () => styles.getPropertyValue(property).trim()
  const lineColor = color('--chart-line')
  const axisColor = color('--muted')
  const gridColor = color('--line')
  return new Chart(canvas, {
    type: kind,
    data: {
      labels,
      datasets: [{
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
        tooltip: { callbacks: { label: (context) => `${y}: ${values[context.dataIndex]}` } },
      },
      scales: {
        x: {
          title: { display: true, text: x, color: axisColor },
          border: { color: gridColor },
          grid: { display: false },
          ticks: { color: axisColor, maxTicksLimit: 12, maxRotation: 25 },
        },
        y: {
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
