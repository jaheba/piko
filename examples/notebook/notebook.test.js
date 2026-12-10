import assert from 'node:assert/strict'
import { readFile, readdir } from 'node:fs/promises'
import { test } from 'node:test'
import { createKernel, framePreview } from './kernel.js'
import { notebooks } from './notebooks.js'

const sourceDirectory = new URL('../../src/piko/', import.meta.url)
const sources = new Map()
for (const name of await readdir(sourceDirectory)) {
  if (name.endsWith('.py')) {
    sources.set(`/data/piko/${name}`, await readFile(new URL(name, sourceDirectory), 'utf8'))
  }
}
sources.set('/data/notebook_plot.py', await readFile(new URL('./notebook_plot.py', import.meta.url), 'utf8'))
sources.set('/data/dow_jones_2011.csv', await readFile(new URL('../data/dow_jones_2011.csv', import.meta.url), 'utf8'))
sources.set('/data/iris.csv', await readFile(new URL('../data/iris.csv', import.meta.url), 'utf8'))

await test('Piko notebooks execute in a persistent Monty WASM kernel', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const expected = {
    sales: [['Europe', 315, 2], ['Americas', 305, 2], ['Asia Pacific', 145, 1]],
    invoices: [['B', 1000, 1250, 250], ['C', 900, 800, -100], ['D', 400, null, null]],
    models: [['large', 1, 2], ['small', 0.75, 2]],
    iris: [
      [5.1, 3.5, 1.4, 0.2, 'Iris-setosa'],
      [4.9, 3.0, 1.4, 0.2, 'Iris-setosa'],
      [4.7, 3.2, 1.3, 0.2, 'Iris-setosa'],
      [4.6, 3.1, 1.5, 0.2, 'Iris-setosa'],
      [5.0, 3.6, 1.4, 0.2, 'Iris-setosa'],
    ],
    'stock-market': [
      ['INTC', '2011-04-21', 1953, 2146, 19300 / 1953, 302470339],
      ['INTC', '2011-04-29', 2137, 2315, 17800 / 2137, 466579710],
      ['BAC', '2011-01-14', 1417, 1525, 10800 / 1417, 760935694],
      ['HPQ', '2011-01-07', 4222, 4509, 28700 / 4222, 100020724],
      ['MRK', '2011-04-29', 3370, 3595, 22500 / 3370, 83960030],
    ],
  }

  for (const notebook of notebooks) {
    await kernel.restart()
    let result
    let lastFrame
    for (const { code } of notebook.cells) {
      result = await kernel.run(code)
      assert.ifError(result.error)
      const frame = framePreview(result.value)
      if (frame) {
        lastFrame = frame
        assert.deepEqual(framePreview(result.value, 1).rows, frame.rows.slice(0, 1))
      }
    }
    assert.deepEqual(lastFrame.rows, expected[notebook.id])
    if (notebook.id === 'sales') {
      assert.equal(result.value.name, '_NotebookPlot')
      assert.equal(result.value.attributes.kind, 'bar')
      assert.deepEqual(result.value.attributes.labels, expected.sales.map(([region]) => region))
      assert.deepEqual(result.value.attributes.values, expected.sales.map(([, revenue]) => revenue))
    } else if (notebook.id === 'stock-market') {
      assert.equal(result.value.name, '_NotebookPlot')
      const { kind, title, labels, values } = result.value.attributes
      assert.equal(kind, 'line')
      assert.equal(title, 'INTC weekly closing price (USD)')
      assert.equal(labels.length, 25)
      assert.equal(values.length, 25)
      assert.deepEqual([labels[0], values[0]], ['2011-01-07', 20.66])
      assert.deepEqual([labels.at(-1), values.at(-1)], ['2011-06-24', 21.20])
    } else if (notebook.id === 'iris') {
      assert.equal(result.value.name, '_NotebookPlot')
      const { kind, color, groups, labels, values } = result.value.attributes
      assert.equal(kind, 'scatter')
      assert.equal(color, 'species')
      const species = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
      assert.deepEqual(groups, species.flatMap((name) => Array(50).fill(name)))
      assert.equal(labels.length, 150)
      assert.equal(values.length, 150)
      assert.deepEqual([0, 50, 100].map((row) => [labels[row], values[row]]), [
        [1.4, 0.2], [4.7, 1.4], [6.0, 2.5],
      ])
    }
  }

  assert.ifError((await kernel.run('marker = 42')).error)
  const failed = await kernel.run('print("before error")\n1 / 0')
  assert.equal(failed.printed, 'before error\n')
  assert.match(String(failed.error), /ZeroDivisionError/)
  assert.equal((await kernel.run('marker')).value, 42)
  await kernel.restart()
  assert.match(String((await kernel.run('marker')).error), /NameError/)
  assert.equal((await kernel.run('6 * 7')).value, 42)
})

await test('scatter plots keep numeric coordinates and align groups after skipping invalid pairs', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const result = await kernel.run(`import piko as pk
from notebook_plot import plot

points = pk.DataFrame({
    "x": [1.0, None, 2.0, float("inf"), 4.0],
    "y": [4.0, 5.0, float("nan"), 1.0, -3.0],
    "group": ["a", "b", "b", "b", "c"],
})
plot(points, x="x", y="y", kind="scatter", color="group")`)
  assert.ifError(result.error)
  const { labels, values, groups } = result.value.attributes
  assert.deepEqual([labels, values, groups], [[1, 4], [4, -3], ['a', 'c']])

  const invalid = await kernel.run('plot(points, x="group", y="y", kind="scatter")')
  assert.match(String(invalid.error), /scatter x column must be numeric/)
})

await test('line plots keep row order and show gaps for missing observations', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const result = await kernel.run(`import piko as pk
from notebook_plot import plot

series = pk.DataFrame({"day": ["Tue", "Wed", "Thu", "Fri"], "score": [-1.0, None, float("nan"), 2.0]})
plot(series, x="day", y="score", kind="line")`)
  assert.ifError(result.error)
  assert.equal(result.value.attributes.kind, 'line')
  assert.deepEqual(result.value.attributes.labels, ['Tue', 'Wed', 'Thu', 'Fri'])
  assert.deepEqual(result.value.attributes.values, [-1, null, null, 2])

  const invalid = await kernel.run('plot(series, x="score", y="day")')
  assert.match(String(invalid.error), /plot y column must be numeric/)
})
