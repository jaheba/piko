import { CollectString, Monty, NOT_HANDLED } from '@pydantic/monty/wasm'

export const notebookRoot = '/data'

export async function createKernel(sources) {
  const pool = await Monty.create({ maxProcesses: 1 })
  let session

  async function restart() {
    await session?.close()
    session = await pool.checkout({
      scriptName: 'notebook.py',
      limits: { maxFeedDurationSecs: 2, maxMemory: 32_000_000 },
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
    async run(code) {
      const printed = new CollectString(32_768)
      const started = performance.now()
      let value = null
      let error = null
      try {
        value = await session.feedRun(code, {
          cwd: notebookRoot,
          printCallback: printed,
          // Serve bundled Python sources and datasets without reading host paths.
          os: (name, [path]) => name === 'Path.read_text' ? sources.get(path) ?? NOT_HANDLED : NOT_HANDLED,
        })
      } catch (caught) {
        error = caught
      }
      return { value, error, printed: printed.output, elapsed: performance.now() - started }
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
