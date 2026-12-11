import assert from 'node:assert/strict'
import { readFile, readdir } from 'node:fs/promises'
import { test } from 'node:test'
import { createKernel, framePreview, seriesPreview } from './kernel.js'
import { importPath, notebookRoot, parseNotebook } from './workspace.js'

const sourceDirectory = new URL('../../src/piko/', import.meta.url)
const sources = new Map()
const notebooks = []
for (const [directory, folder, ext] of [
  [sourceDirectory, 'piko', '.py'],
  [new URL('../data/', import.meta.url), 'data', '.csv'],
  [new URL('./notebooks/', import.meta.url), 'notebooks', '.ipynb'],
]) {
  for (const name of await readdir(directory)) {
    if (!name.endsWith(ext)) continue
    const path = `${notebookRoot}/${folder}/${name}`
    const text = await readFile(new URL(name, directory), 'utf8')
    sources.set(path, text)
    if (ext === '.ipynb') notebooks.push(parseNotebook(path, text))
  }
}
sources.set(`${notebookRoot}/notebook_plot.py`, await readFile(new URL('./notebook_plot.py', import.meta.url), 'utf8'))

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

await test('imported notebook files can read added CSVs in the running kernel', async (t) => {
  const files = new Map(sources)
  const kernel = await createKernel(files)
  t.after(() => kernel.close())
  const path = importPath('café.csv', files)
  assert.equal(path, `${notebookRoot}/data/café.csv`)
  files.set(path, 'name,total\ncoffee,2\ntea,3\n')
  assert.equal(importPath('café.csv', files), `${notebookRoot}/data/café (2).csv`)

  const uploaded = parseNotebook(importPath('analysis.ipynb', files), JSON.stringify({
    nbformat: 4,
    cells: [
      { cell_type: 'markdown', source: ['# Note\n', 'Text stays a text cell'] },
      { cell_type: 'code', source: 'import piko as pk\npk.read_csv("data/café.csv")' },
    ],
  }))
  assert.equal(uploaded.path, `${notebookRoot}/notebooks/analysis.ipynb`)
  assert.deepEqual(uploaded.cells[0], { type: 'text', title: 'Cell 1', code: '# Note\nText stays a text cell' })
  const read = await kernel.run(uploaded.cells[1].code)
  assert.ifError(read.error)
  assert.deepEqual(framePreview(read.value).rows, [['coffee', 2], ['tea', 3]])

  const listing = await kernel.run('from pathlib import Path\n[p.name for p in Path("data").iterdir()]')
  assert.ifError(listing.error)
  assert.ok(listing.value.includes('café.csv'))
  const legacy = await kernel.run('Path("iris.csv").read_text().splitlines()[0]')
  assert.match(legacy.value, /petal_length_cm/)
})

await test('range joins fit the notebook kernel memory limit', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const result = await kernel.run(`import piko as pk
points = pk.DataFrame({"x": list(range(800))})
bands = pk.DataFrame({"lo": list(range(800)), "hi": list(range(1, 801))})
points.join_where(bands, pk.col("x").is_between("lo", "hi", closed="left")).height`)
  assert.ifError(result.error)
  assert.equal(result.value, 800)
})

await test('Series outputs keep dtype, names, nulls, and rows up to the preview limit', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const run = async (code) => {
    const result = await kernel.run(code)
    assert.ifError(result.error)
    return seriesPreview(result.value)
  }

  const named = await run('import piko as pk\npk.DataFrame({"units": [2, None, 3]}).get_column("units")')
  assert.deepEqual(named, {
    height: 3, width: 1, columns: [{ name: 'units', dtype: 'Int64' }], rows: [[2], [null], [3]],
  })
  const empty = await run('pk.Series(dtype=pk.String)')
  assert.deepEqual(empty.columns, [{ name: 'value', dtype: 'String' }])
  assert.deepEqual(empty.rows, [])
  const long = await run('pk.Series(range(100))')
  assert.equal(long.height, 100)
  assert.equal(long.rows.length, 30)
  assert.deepEqual(long.rows.at(-1), [29])
  const lists = await run('pk.Series("groups", [[1, None], [], None])')
  assert.deepEqual(lists.columns, [{ name: 'groups', dtype: 'List(Int64)' }])
  assert.deepEqual(lists.rows, [[[1, null]], [[]], [null]])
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
