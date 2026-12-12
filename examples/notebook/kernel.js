import { CollectString, Monty, MontyComplete, MontyFileHandle, NOT_HANDLED } from '@pydantic/monty/wasm'
import { browserModule } from './js.js'
import { createControls } from './controls.js'
import { notebookRoot } from './workspace.js'

function readWorkspace(files, name, [path, mode]) {
  if (name === 'open' || name === 'Path.read_text' || name === 'Path.read_bytes') {
    // Older saved drafts used the two example CSVs directly from the workspace root.
    const oldCsv = /^(?:\/data|\/workspace)\/(iris\.csv|dow_jones_2011\.csv)$/.exec(path)
    const text = files.get(oldCsv ? `${notebookRoot}/data/${oldCsv[1]}` : path)
    if (text === undefined) return NOT_HANDLED
    if (name === 'open') {
      return mode === 'r' || mode === 'rb' ? new MontyFileHandle(path, mode) : NOT_HANDLED
    }
    return name === 'Path.read_text' ? text : new TextEncoder().encode(text)
  }

  const prefix = path === '/' ? '/' : `${path}/`
  if (name === 'Path.is_file') return files.has(path)
  if (name === 'Path.exists' || name === 'Path.is_dir') {
    if (name === 'Path.exists' && files.has(path)) return true
    return [...files.keys()].some((file) => file.startsWith(prefix))
  }
  if (name === 'Path.iterdir') {
    const children = [...files.keys()].filter((file) => file.startsWith(prefix))
    if (!children.length) return NOT_HANDLED
    return [...new Set(children.map((file) => prefix + file.slice(prefix.length).split('/')[0]))].sort()
  }
  return NOT_HANDLED
}

export async function createKernel(sources, allowFetch = () => true, createWorker) {
  // Replacing the worker on restart releases its high-water WASM allocation.
  const pool = await Monty.create({ maxProcesses: 1, maxCheckoutsPerWorker: 1, createWorker })
  const browser = browserModule(allowFetch)
  const controls = createControls()
  let session

  function resume(step) {
    // Parquet expects synchronous seek/read. Suspend Python while the
    // browser fetches each range instead of returning a Python coroutine.
    let read
    if (step.functionName === '_browser.file_size') read = browser.attrs.file_size
    else if (step.functionName === '_browser.read_range') read = browser.attrs.read_range
    else return step.resumeAuto()

    return read(...step.args).then(
      (result) => step.resume(result),
      (error) => step.resumeError(error),
    )
  }

  async function restart() {
    await session?.close()
    session = await pool.checkout({
      scriptName: 'notebook.py',
      externalModules: { _browser: browser, notebook_controls: controls.module },
      limits: { maxFeedDurationSecs: 10, maxMemory: 32_000_000 },
    })
  }

  try {
    await restart()
  } catch (error) {
    await pool.close()
    throw error
  }

  return {
    restart,
    async run(code, inputs = new Map()) {
      const panel = controls.start(inputs)
      const printed = new CollectString(32_768)
      const started = performance.now()
      let value = null
      let error = null
      try {
        let step = await session.feedStart(code, {
          cwd: notebookRoot,
          printCallback: printed,
          os: (name, args) => readWorkspace(sources, name, args),
        })
        while (!(step instanceof MontyComplete)) step = await resume(step)
        value = step.output
      } catch (caught) {
        error = caught
      }
      return { value, error, panel, printed: printed.output, elapsed: performance.now() - started }
    },
    async close() {
      try {
        await session?.close()
      } finally {
        await pool.close()
      }
    },
  }
}

export function framePreview(value, limit = 30) {
  const attrs = value?.attributes
  // WASM exports Python instances as attribute-only proxies. Piko stores its
  // values by column, so transpose only the rows we're going to render.
  if (value?.name !== 'DataFrame' || !(attrs?._columns instanceof Map) || !(attrs.schema instanceof Map)) {
    return null
  }
  const [height, width] = attrs.shape
  const columns = [...attrs._columns].map(([name, values]) => ({ name, values, dtype: attrs.schema.get(name) }))
  const rows = width ? Array.from({ length: Math.min(height, limit) }, (_, index) =>
    columns.map(({ values }) => values[index]),
  ) : []
  return { height, width, columns, rows }
}

export function seriesPreview(value, limit = 30) {
  if (value?.name !== 'Series') return null
  const { name, dtype, _values: values } = value.attributes ?? {}
  if (typeof name !== 'string' || typeof dtype !== 'string' || !Array.isArray(values)) return null

  // The proxy exposes Piko's storage, including tuples used to hold list cells.
  const listType = dtype.startsWith('List(')
  return {
    height: values.length,
    width: 1,
    columns: [{ name: name || 'value', dtype }],
    rows: values.slice(0, limit).map((cell) => [listType && Array.isArray(cell) ? [...cell] : cell]),
  }
}
