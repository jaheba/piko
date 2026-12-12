import assert from 'node:assert/strict'
import { readFile, readdir } from 'node:fs/promises'
import { test } from 'node:test'
import { createKernel, framePreview, seriesPreview } from './kernel.js'
import { exportNotebook, importPath, notebookRoot, parseNotebook } from './workspace.js'

const sourceDirectory = new URL('../../piko/src/piko/', import.meta.url)
const sources = new Map()
const notebooks = []
for (const [directory, folder, ext] of [
  [sourceDirectory, 'piko', '.py'],
  [new URL('../../piko-parquet/src/piko/parquet/', import.meta.url), 'piko/parquet', '.py'],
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
for (const name of ['js.py', 'notebook_plot.py']) {
  sources.set(`${notebookRoot}/${name}`, await readFile(new URL(name, import.meta.url), 'utf8'))
}

await test('Piko notebooks execute in a persistent Monty WASM kernel', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const parquet = await readFile(new URL('../../tests/compat/pyarrow_v2.parquet', import.meta.url))
  const ranges = []
  const download = t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(options.credentials, 'omit')
    if (url.href === 'https://raw.githubusercontent.com/jaheba/piko/main/examples/data/orders.csv') {
      return new Response(sources.get(`${notebookRoot}/data/orders.csv`))
    }
    assert.equal(url.href, 'https://raw.githubusercontent.com/jaheba/piko/main/tests/compat/pyarrow_v2.parquet')
    if (options.method === 'HEAD') return new Response(null, { headers: { 'Content-Length': parquet.length } })
    const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(options.headers.Range)
    ranges.push([Number(start), Number(end)])
    return new Response(parquet.subarray(Number(start), Number(end) + 1), { status: 206 })
  })
  const expected = {
    fetch: [['North', 12], ['South', 10]],
    parquet: [[1], [2]],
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
    // The flights demo runs against generated Parquet data in its own test.
    if (notebook.id === 'flights') continue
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

  // Magic, trailer, footer and ID data. Bytes 74–160 hold the two skipped columns.
  assert.deepEqual(ranges, [[0, 3], [429, 436], [161, 428], [4, 73]])
  assert.equal(download.mock.callCount(), 6)
  assert.ifError((await kernel.run('marker = 42')).error)
  const failed = await kernel.run('print("before error")\n1 / 0')
  assert.equal(failed.printed, 'before error\n')
  assert.match(String(failed.error), /ZeroDivisionError/)
  assert.equal((await kernel.run('marker')).value, 42)
  await kernel.restart()
  assert.match(String((await kernel.run('marker')).error), /NameError/)
  assert.equal((await kernel.run('6 * 7')).value, 42)
})

await test('flight controls recompute hourly rates without extra downloads', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const fixture = await kernel.run(`import piko as pk
pk.DataFrame({
    "delay": [-4, 10, 15, 30, 60],
    "distance": [200, 450, 700, 1100, 1500],
    "time": [5.1, 5.6, 12.0, 12.5, 20.0],
}).write_parquet()`)
  assert.ifError(fixture.error)
  const data = fixture.value
  await kernel.restart()
  const download = t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url.href, 'https://raw.githubusercontent.com/uwdata/mosaic/main/data/flights-200k.parquet')
    if (options.method === 'HEAD') return new Response(null, { headers: { 'Content-Length': data.length } })
    const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(options.headers.Range)
    return new Response(data.subarray(Number(start), Number(end) + 1), { status: 206 })
  })

  const { cells } = notebooks.find(({ id }) => id === 'flights')
  for (const { code } of cells.slice(0, -1)) assert.ifError((await kernel.run(code)).error)
  const calls = download.mock.callCount()
  const explore = async (...inputs) => {
    const result = await kernel.run(cells.at(-1).code, new Map(inputs))
    assert.ifError(result.error)
    assert.equal(download.mock.callCount(), calls)
    return result
  }
  const defaults = await explore()
  assert.deepEqual(defaults.panel.fields.map(({ value }) => value), ['All distances', 'All day', 15])
  assert.deepEqual(defaults.panel.metrics.map(({ value }) => value), [5, 3, '60.0%', '22.2 min'])
  assert.deepEqual(defaults.value.attributes.values, [0, 100, 100])
  assert.deepEqual(defaults.value.attributes.details, [2, 2, 1])
  const changed = await explore(['Departure', 'Noon to 6 pm'], ['Late by (min)', 30])
  assert.deepEqual(changed.value.attributes.values, [50])
  assert.deepEqual(changed.panel.metrics.map(({ value }) => value), [2, 1, '50.0%', '22.5 min'])
  const empty = await explore(['Distance', 'Under 500 mi'], ['Departure', 'From 6 pm'])
  assert.match(empty.value, /No flights/)
  assert.equal(empty.panel.fields.length, 3)
})

await test('remote Parquet refuses full downloads and invalid ranges', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const replies = [
    new Response('entire file'),
    new Response('PAR1', { status: 206, headers: { 'Content-Range': 'bytes 4-7/100' } }),
    new Response('PAR', { status: 206 }),
    new Response('PAR1', { status: 206, headers: { 'Content-Range': 'bytes 0-3/100' } }),
  ]
  const download = t.mock.method(globalThis, 'fetch', async (url, options) =>
    options.method === 'HEAD' ? new Response(null, { headers: { 'Content-Length': 100 } }) : replies.shift())
  const plan = await kernel.run(`import js
import piko as pk
source = js.open_url("https://example.org/file.parquet")
query = pk.scan_parquet(source).select("id")`)
  assert.ifError(plan.error)
  assert.equal(download.mock.callCount(), 0)
  assert.match(String((await kernel.run('query.collect()')).error), /Expected HTTP 206/)
  assert.match(String((await kernel.run('query.collect()')).error), /bytes 4-7/)
  assert.match(String((await kernel.run('query.collect()')).error), /Truncated/)
  assert.equal((await kernel.run('source.read(4).decode()')).value, 'PAR1')
})

await test('js.fetch exposes one-shot response bodies across cells and restarts', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const download = t.mock.method(globalThis, 'fetch', async (url) => {
    if (url.pathname === '/missing') return new Response('No records', { status: 404, statusText: 'Not Found' })
    return Response.json([{ city: 'Zürich', total: 3 }])
  })

  assert.ifError((await kernel.run('import js\nimport piko as pk')).error)
  assert.equal(download.mock.callCount(), 0)
  const result = await kernel.run('r = await js.fetch("https://example.org/orders")\n[r.ok, r.status]')
  assert.ifError(result.error)
  assert.deepEqual(result.value, [true, 200])
  const records = await kernel.run('pk.from_dicts(await r.json())')
  assert.ifError(records.error)
  assert.deepEqual(framePreview(records.value).rows, [['Zürich', 3]])
  assert.match(String((await kernel.run('await r.text()')).error), /TypeError/)

  await kernel.restart()
  const missing = await kernel.run(`from js import fetch
r = await fetch("https://example.org/missing")
[r.ok, r.status, r.statusText, await r.text()]`)
  assert.ifError(missing.error)
  assert.deepEqual(missing.value, [false, 404, 'Not Found', 'No records'])
})

await test('denied downloads and network errors leave the kernel usable', async (t) => {
  const kernel = await createKernel(sources, (origin) => origin === 'https://example.org')
  t.after(() => kernel.close())
  const download = t.mock.method(globalThis, 'fetch', async () => { throw new TypeError('Failed to fetch') })

  assert.ifError((await kernel.run('from js import fetch')).error)
  assert.match(String((await kernel.run('await fetch("file:///data.csv")')).error), /HTTP or HTTPS/)
  assert.match(String((await kernel.run('await fetch("https://example.org/", {"method": "POST"})')).error), /TypeError/)
  assert.match(String((await kernel.run('await fetch("https://other.example/")')).error), /cancelled/)
  assert.equal(download.mock.callCount(), 0)
  assert.match(String((await kernel.run('await fetch("https://example.org/")')).error), /Failed to fetch/)
  assert.equal((await kernel.run('6 * 7')).value, 42)
})

await test('js.fetch stops oversized streams before sending the body to Monty', async (t) => {
  const kernel = await createKernel(sources)
  t.after(() => kernel.close())
  const chunk = new Uint8Array(1_000_000)
  let sent = 0
  let cancelled = false
  t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream({
    pull(controller) {
      if (sent++ < 36) controller.enqueue(chunk)
      else controller.close()
    },
    cancel() { cancelled = true },
  })))

  const result = await kernel.run('import js\nr = await js.fetch("https://example.org/large")\nawait r.bytes()')
  assert.match(String(result.error), /Download exceeds 32 MB/)
  assert.equal(cancelled, true)
  assert.equal((await kernel.run('r.status')).value, 200)
})

await test('notebook download keeps edits, attachments and metadata across cell changes', () => {
  const path = '/workspace/notebooks/demo.ipynb'
  const source = JSON.stringify({
    nbformat: 4, nbformat_minor: 5, metadata: { piko: { title: 'Field notes' } },
    cells: [
      { id: 'old', cell_type: 'code', source: 'removed' },
      { id: 'note', cell_type: 'markdown', source: ['# Café'], metadata: {}, attachments: { plot: {} } },
      { id: 'piko-1', cell_type: 'code', source: '1', metadata: { tags: ['keep'] }, execution_count: 2, outputs: [{}] },
    ],
  })
  const [, note, code] = parseNotebook(path, source).cells
  const edited = exportNotebook(source, [note, { ...code, code: '2' }, { type: 'code', title: 'New', code: '3' }])
  const { cells, metadata } = JSON.parse(edited)

  assert.equal(metadata.piko.title, 'Field notes')
  assert.deepEqual(cells[0].attachments, { plot: {} })
  assert.equal(cells[1].id, 'piko-1')
  assert.deepEqual(cells[1].metadata.tags, ['keep'])
  assert.notEqual(cells[2].id, 'piko-1')
  assert.equal(cells[2].metadata.piko.title, 'New')
  for (const cell of cells.slice(1)) {
    assert.equal(cell.execution_count, null)
    assert.deepEqual(cell.outputs, [])
  }
  assert.deepEqual(parseNotebook(path, edited).cells.map(cell => cell.code), ['# Café', '2', '3'])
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
  assert.deepEqual(uploaded.cells[0], { type: 'text', title: 'Cell 1', code: '# Note\nText stays a text cell', sourceIndex: 0 })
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
