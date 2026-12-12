import { Compartment, EditorState } from '@codemirror/state'
import { indentWithTab } from '@codemirror/commands'
import { EditorView, keymap, lineNumbers } from '@codemirror/view'
import { minimalSetup } from 'codemirror'
import { drawPlot } from './charts.js'
import { renderControls } from './controls.js'
import { mountDataEditor } from './data-editor.js'
import { downloadFile, mountFiles } from './files.js'
import jsSource from './js.py?raw'
import { createKernel, framePreview, seriesPreview } from './kernel.js'
import plotSource from './notebook_plot.py?raw'
import { pythonExtensions } from './python-editor.js'
import { exportNotebook, importPath, isNotebook, notebookRoot, openBrowserStorage, parseNotebook, storedFiles, storeFile } from './workspace.js'
import workspace from './workspace.html?raw'
import './style.css'

document.querySelector('#content').innerHTML = workspace

const sourceFiles = import.meta.glob('../../piko/src/piko/*.py', { eager: true, import: 'default', query: '?raw' })
const parquetFiles = import.meta.glob('../../piko-parquet/src/piko/parquet/*.py', { eager: true, import: 'default', query: '?raw' })
const dataFiles = import.meta.glob('../data/*.csv', { eager: true, import: 'default', query: '?raw' })
const notebookFiles = import.meta.glob('./notebooks/*.ipynb', { eager: true, import: 'default', query: '?raw' })
const sources = new Map(Object.entries(sourceFiles).map(([path, code]) => [path.replace('../../piko/src', notebookRoot), code]))
for (const [path, code] of Object.entries(parquetFiles)) {
  sources.set(path.replace('../../piko-parquet/src', notebookRoot), code)
}
sources.set(`${notebookRoot}/js.py`, jsSource)
sources.set(`${notebookRoot}/notebook_plot.py`, plotSource)
for (const [path, text] of Object.entries(dataFiles)) sources.set(`${notebookRoot}${path.slice(2)}`, text)
const notebooks = new Map()
for (const [name, text] of Object.entries(notebookFiles)) {
  const path = `${notebookRoot}${name.slice(1)}`
  sources.set(path, text)
  notebooks.set(path, parseNotebook(path, text))
}
const storageKey = 'piko-notebook-v1'
const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map((node) => [node.id, node]))
const icons = {
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>',
  play: '<path d="m9 5 11 7-11 7V5Z" fill="currentColor" stroke="none"/>',
  rewind: '<path d="M12 5 2 12l10 7V5Zm10 0L12 12l10 7Z" fill="currentColor" stroke="none"/>',
  restart: '<path d="M4 12a8 8 0 1 1 2.4 5.7M4 5v7h7"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  book: '<path d="M4 5h6a2 2 0 0 1 2 2v13a2 2 0 0 0-2-2H4V5Zm16 0h-6a2 2 0 0 0-2 2v13a2 2 0 0 1 2-2h6V5Z"/>',
}
const editable = new Compartment()
const editorTheme = new Compartment()
const darkEditor = EditorView.theme({}, { dark: true })
const drafts = loadDrafts()
const allowedOrigins = new Set()
let current
let cells = []
let kernel
let database
let busy = false
let importing = false
let execution = 0

function element(tag, className, content) {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (content !== undefined) node.textContent = content
  return node
}

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('viewBox', '0 0 24 24')
  svg.setAttribute('fill', 'none')
  svg.setAttribute('stroke', 'currentColor')
  svg.setAttribute('stroke-width', '1.7')
  svg.setAttribute('stroke-linecap', 'round')
  svg.setAttribute('stroke-linejoin', 'round')
  svg.setAttribute('aria-hidden', 'true')
  svg.innerHTML = icons[name]
  return svg
}

function loadDrafts() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey))
    if (saved && saved.cells && typeof saved.cells === 'object') return saved
  } catch {
    // The notebook still runs when browser storage is unavailable.
  }
  return { active: null, cells: {} }
}

function saveDrafts() {
  drafts.active = current.id
  drafts.cells[current.id] = cells.map((cell) => cell.editor ? {
    type: 'code', title: cell.title, code: cell.editor.state.doc.toString(), sourceIndex: cell.sourceIndex,
  } : cell)
  persistDrafts()
  updateRestoreControl()
}

function persistDrafts() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(drafts))
  } catch {
    // Keep edits in this tab when storage is disabled or full.
  }
}

function hasNotebookEdits() {
  const saved = current && drafts.cells[current.id]
  const original = current?.cells
  return Array.isArray(saved) && (saved.length !== original.length || saved.some((cell, index) => {
    const source = original[index]
    return cell?.code !== source.code || cell?.title !== source.title || (cell?.type ?? 'code') !== source.type
  }))
}

function updateRestoreControl() {
  ui['restore-notebook'].disabled = busy || importing || !hasNotebookEdits()
}

function setStatus(state, label) {
  ui.runtime.dataset.state = state
  ui.runtime.textContent = label
  ui.runtime.removeAttribute('title')
}

function updateControls() {
  ui['run-all'].disabled = busy || !kernel || !cells.some((cell) => cell.editor)
  ui.restart.disabled = busy
  ui['add-cell'].disabled = busy
  ui['add-files'].disabled = !current || busy || importing
  fileBrowser.select(dataEditor.path ?? current?.path, busy || importing)
  updateRestoreControl()
  for (const cell of cells) {
    if (!cell.editor) continue
    cell.run.disabled = busy || !kernel
    cell.remove.disabled = busy
    updatePanel(cell)
    cell.editor.dispatch({ effects: editable.reconfigure(EditorView.editable.of(!busy)) })
  }
}

function openNotebook(path) {
  const notebook = notebooks.get(path)
  if (!notebook || busy || importing) return
  dataEditor.close()
  ui['notebook-pane'].hidden = false
  if (notebook === current) {
    updateControls()
    return
  }
  saveDrafts()
  showNotebook(notebook)
  const url = new URL(location.href)
  if (url.searchParams.has('notebook')) {
    url.searchParams.delete('notebook')
    history.replaceState(null, '', url)
  }
  saveDrafts()
  resetKernel()
}

function openFile(path) {
  if (isNotebook(path)) return openNotebook(path)
  if (busy || importing) return
  ui['notebook-pane'].hidden = true
  dataEditor.open(path)
  fileBrowser.select(path, false)
}

function showNotebook(notebook) {
  allowedOrigins.clear()
  for (const cell of cells) {
    cell.chart?.destroy()
    cell.editor?.destroy()
  }
  ui.cells.replaceChildren()
  cells = []
  current = notebook
  ui['download-notebook'].disabled = false
  ui['notebook-title'].textContent = notebook.title
  ui['notebook-description'].textContent = notebook.description
  const saved = drafts.cells[notebook.id]
  const entries = Array.isArray(saved) && saved.every((cell) =>
    typeof cell?.title === 'string' && typeof cell.code === 'string',
  ) ? saved : notebook.cells
  // Match pre-download drafts in order so repeated titles cannot reuse a cell ID.
  let previous = -1
  for (const entry of entries) {
    if (entry.sourceIndex === undefined) {
      entry.sourceIndex = notebook.cells.findIndex((cell, index) =>
        index > previous && cell.title === entry.title && cell.type === (entry.type ?? 'code'),
      )
    }
    if (Number.isInteger(entry.sourceIndex) && entry.sourceIndex > previous) previous = entry.sourceIndex

    if (entry.type === 'text') {
      cells.push(entry)
      ui.cells.append(element('pre', 'text-cell', entry.code))
    } else {
      addCell(entry)
    }
  }
  updateControls()
}

function cellButton(label, symbol, className) {
  const button = element('button', className)
  button.type = 'button'
  button.title = label
  button.setAttribute('aria-label', label)
  button.append(icon(symbol))
  return button
}

function addCell({ title = 'Code', code = '', sourceIndex = null } = {}) {
  const cell = {
    title, sourceIndex,
    marker: element('span', 'execution-count', '[ ]'),
    output: element('div', 'cell-output'),
    run: cellButton(`Run cell: ${title}`, 'play', 'cell-run'),
    remove: cellButton(`Remove cell: ${title}`, 'close', 'cell-remove'),
  }
  const article = element('section', 'cell')
  article.setAttribute('aria-label', title)
  const header = element('div', 'cell-header')
  const controls = element('div', 'cell-controls')
  controls.append(cell.marker, cell.run, cell.remove)
  header.append(element('h2', '', title), controls)
  const source = element('div', 'cell-source')
  cell.output.setAttribute('aria-live', 'polite')
  cell.output.hidden = true
  article.append(header, source, cell.output)
  ui.cells.append(article)

  cell.editor = new EditorView({
    parent: source,
    state: EditorState.create({
      doc: code,
      extensions: [
        keymap.of([{ key: 'Shift-Enter', run: () => { runCells([cell]); return true } }, indentWithTab]),
        minimalSetup, lineNumbers(), pythonExtensions, EditorView.lineWrapping,
        editorTheme.of(document.documentElement.classList.contains('dark') ? darkEditor : []),
        EditorView.contentAttributes.of({ 'aria-label': `Python code: ${title}` }),
        editable.of(EditorView.editable.of(!busy)),
        EditorView.updateListener.of(({ docChanged }) => {
          if (docChanged) {
            saveDrafts()
            cell.output.classList.toggle('edited', cell.editor.state.doc.toString() !== cell.executedCode)
            updatePanel(cell)
          }
        }),
      ],
    }),
  })
  cell.run.addEventListener('click', () => runCells([cell]))
  cell.remove.addEventListener('click', () => {
    cells.splice(cells.indexOf(cell), 1)
    cell.chart?.destroy()
    cell.editor.destroy()
    article.remove()
    saveDrafts()
    ui['add-cell'].focus()
    updateControls()
  })
  cells.push(cell)
  return cell
}

function pad(value, digits = 2) {
  return String(value).padStart(digits, '0')
}

function clockText(seconds) {
  return `${pad(Math.floor(seconds / 3600))}:${pad(Math.floor(seconds / 60) % 60)}:${pad(seconds % 60)}`
}

function temporalText(value) {
  if (value.__monty_type__ === 'TimeDelta') {
    const days = value.days ? `${value.days} ${Math.abs(value.days) === 1 ? 'day' : 'days'}, ` : ''
    const fraction = value.microseconds ? `.${pad(value.microseconds, 6)}` : ''
    return `${days}${clockText(value.seconds)}${fraction}`
  }

  const date = `${pad(value.year, 4)}-${pad(value.month)}-${pad(value.day)}`
  if (value.__monty_type__ === 'Date') return date
  const fraction = value.microsecond ? `.${pad(value.microsecond, 6)}` : ''
  const time = `${pad(value.hour)}:${pad(value.minute)}:${pad(value.second)}${fraction}`
  // Compose the timestamp directly to keep Python's microseconds and UTC offset.
  if (value.offsetSeconds === undefined) return `${date}T${time}`
  const offset = Math.abs(value.offsetSeconds)
  const sign = value.offsetSeconds < 0 ? '-' : '+'
  const offsetText = offset % 60 ? clockText(offset) : clockText(offset).slice(0, 5)
  return `${date}T${time}${sign}${offsetText}`
}

function textValue(value, depth = 0, quoteStrings = false) {
  if (value === null || value === undefined) return 'None'
  if (typeof value === 'string') {
    const preview = value.length > 2000 ? `${value.slice(0, 2000)}…` : value
    return quoteStrings ? JSON.stringify(preview) : preview
  }
  if (typeof value === 'boolean') return value ? 'True' : 'False'
  if (typeof value !== 'object') return String(value)
  if (depth >= 3) return '…'
  const nested = (item) => textValue(item, depth + 1, true)
  if (Array.isArray(value)) {
    const items = value.slice(0, 30).map(nested)
    if (value.length > 30) items.push('…')
    if (value.__tuple__) return `(${items.join(', ')}${value.length === 1 ? ',' : ''})`
    return `[${items.join(', ')}]`
  }
  if (value instanceof Map || value instanceof Set) {
    const items = []
    for (const item of value) {
      if (items.length === 30) {
        items.push('…')
        break
      }
      items.push(value instanceof Map ? `${nested(item[0])}: ${nested(item[1])}` : nested(item))
    }
    return value instanceof Set && !items.length ? 'set()' : `{${items.join(', ')}}`
  }
  if (value.name && value.attributes) return `<${value.name} instance>`
  if (['Date', 'DateTime', 'TimeDelta'].includes(value.__monty_type__)) return temporalText(value)
  if (value.__monty_type__) return String(value.value ?? value.__monty_type__)
  return Object.prototype.toString.call(value)
}

function renderTablePreview({ height, width, columns, rows }, kind) {
  const wrapper = element('div', 'frame')
  const caption = element('div', 'frame-caption')
  const unit = kind === 'Series' ? 'value' : 'row'
  const count = `${height} ${unit}${height === 1 ? '' : 's'}`
  const size = kind === 'Series' ? count : `${count} × ${width} ${width === 1 ? 'column' : 'columns'}`
  caption.append(
    element('strong', '', kind),
    element('span', '', size),
  )
  wrapper.append(caption)
  if (!width) return wrapper
  wrapper.append(renderTable(columns, rows, `${kind} values`))
  if (rows.length < height) wrapper.append(element('p', 'frame-note', `Showing the first ${rows.length} ${unit}s`))
  return wrapper
}

function renderTable(columns, rows, label) {
  const scroll = element('div', 'frame-scroll')
  scroll.tabIndex = 0
  scroll.setAttribute('role', 'region')
  scroll.setAttribute('aria-label', label)
  const table = element('table', '')
  table.setAttribute('aria-label', label)
  const head = table.createTHead().insertRow()
  for (const { name, dtype } of columns) {
    const heading = element('th', '')
    heading.scope = 'col'
    heading.append(element('span', 'column-name', name))
    if (dtype) heading.append(element('span', 'column-type', dtype))
    head.append(heading)
  }
  const body = table.createTBody()
  for (const row of rows) {
    const tr = body.insertRow()
    for (const value of row) {
      const numeric = typeof value === 'number' || typeof value === 'bigint'
      tr.append(element('td', value === null ? 'null' : numeric ? 'numeric' : '', value === null ? 'null' : textValue(value)))
    }
  }
  scroll.append(table)
  return scroll
}

function renderPlot(cell, plot) {
  const wrapper = element('figure', 'plot')
  const chartArea = element('div', 'plot-canvas')
  const canvas = element('canvas', '')
  canvas.setAttribute('role', 'img')
  const groupedBy = plot.color ? ` grouped by ${plot.color}` : ''
  canvas.setAttribute('aria-label', `${plot.title}, ${plot.kind} chart${groupedBy}`)
  chartArea.append(canvas)

  const details = element('details', 'plot-data')
  const rows = plot.labels.map((label, index) => [label, plot.values[index]])
  const columns = [{ name: plot.x }, { name: plot.y }]
  if (plot.groups) {
    columns.push({ name: plot.color })
    for (const [index, row] of rows.entries()) row.push(plot.groups[index])
  }
  if (plot.detail) {
    columns.push({ name: plot.detail })
    for (const [index, row] of rows.entries()) row.push(plot.details[index])
  }
  details.append(element('summary', '', 'View chart data'), renderTable(columns, rows, 'Chart data'))
  wrapper.append(element('figcaption', '', plot.title), chartArea, details)
  cell.output.append(wrapper)
  cell.chart = drawPlot(canvas, plot)
}

function updatePanel(cell) {
  // Changing a field must never execute new edits before an explicit run.
  const disabled = busy || !kernel || cell.output.classList.contains('edited')
  for (const input of cell.output.querySelectorAll('.field-row :is(input, select, button)')) {
    input.disabled = disabled
  }
}

async function changePanel(cell, values, input) {
  const selector = '.field-row :is(input, select, button)'
  const index = [...cell.output.querySelectorAll(selector)].indexOf(input)
  await runCells([cell], false, values)
  cell.output.querySelectorAll(selector)[index]?.focus({ preventScroll: true })
}

function renderResult(cell, { value, printed, panel, error, elapsed }) {
  const output = cell.output
  cell.chart?.destroy()
  cell.chart = undefined
  output.hidden = false
  output.classList.remove('edited')
  const status = element('div', `output-status${error ? ' failed' : ''}`)
  status.append(element('strong', '', error ? 'Error' : 'Output'), element('span', '', `${Math.round(elapsed)} ms`))
  status.append(element('span', 'edited-label', 'Code edited since run'))
  output.replaceChildren(status)
  if (panel.fields.length || panel.metrics.length) {
    output.append(renderControls(panel, (values, input) => changePanel(cell, values, input)))
  }
  if (printed) output.append(element('pre', 'stdout', printed))
  if (error) {
    output.append(element('pre', 'error-text', typeof error.display === 'function' ? error.display('traceback') : String(error)))
  } else if (value?.name === '_NotebookPlot') {
    renderPlot(cell, value.attributes)
  } else if (value !== null) {
    const series = seriesPreview(value)
    const preview = series ?? framePreview(value)
    output.append(preview ? renderTablePreview(preview, series ? 'Series' : 'DataFrame') :
      element('pre', 'value', textValue(value, 0, true)))
  } else if (!printed && !panel.fields.length && !panel.metrics.length) {
    output.append(element('p', 'no-output', 'Cell completed'))
  }
}

function clearOutputs() {
  execution = 0
  for (const cell of cells) {
    if (!cell.editor) continue
    cell.chart?.destroy()
    cell.chart = undefined
    cell.marker.textContent = '[ ]'
    cell.output.hidden = true
    cell.output.replaceChildren()
  }
}

function allowFetch(origin) {
  // An imported cell can include workspace data in a request URL.
  if (!current.imported || allowedOrigins.has(origin)) return true
  const message = `Allow this imported notebook to request data from ${origin} and follow redirects?`
  if (!window.confirm(`${message}\n\nRequests can include data from your workspace.`)) return false

  allowedOrigins.add(origin)
  return true
}

function createWorker() {
  ui.memory.hidden = true
  const worker = new Worker(new URL('./monty-worker.js', import.meta.url), { type: 'module' })
  worker.addEventListener('message', (event) => {
    if (event.data.wasmBytes === undefined) return
    // Keep notebook telemetry separate from Monty's request/reply channel.
    event.stopImmediatePropagation()
    ui.memory.textContent = `WASM ${(event.data.wasmBytes / 1e6).toFixed(1)} MB`
    ui.memory.hidden = false
  })
  return worker
}

async function withKernel(task, label, key) {
  if (busy) return
  busy = true
  key?.classList.add('engaged')
  updateControls()
  setStatus('loading', label)
  try {
    if (!kernel) kernel = await createKernel(sources, allowFetch, createWorker)
    await task()
    setStatus('ready', 'Monty ready')
  } catch (error) {
    setStatus('error', 'Kernel unavailable')
    ui.memory.hidden = true
    ui.runtime.title = String(error)
    if (kernel) {
      await kernel.close().catch(() => {})
      kernel = undefined
    }
  } finally {
    busy = false
    key?.classList.remove('engaged')
    updateControls()
  }
}

function resetKernel() {
  return withKernel(async () => {
    await kernel.restart()
    clearOutputs()
  }, 'Restarting Monty', ui.restart)
}

function runCells(selection, fresh = false, inputs) {
  return withKernel(async () => {
    if (fresh) {
      await kernel.restart()
      clearOutputs()
    }
    for (const cell of selection) {
      if (!cell.editor) continue
      cell.marker.textContent = '[*]'
      cell.executedCode = cell.editor.state.doc.toString()
      const result = await kernel.run(cell.executedCode, inputs)
      cell.marker.textContent = `[${++execution}]`
      renderResult(cell, result)
      if (result.error) break
    }
  }, 'Running', selection === cells ? ui['run-all'] : selection[0]?.run)
}

function registerImportedFile(path, text, notebook) {
  sources.set(path, text)
  if (notebook) notebooks.set(path, { ...notebook, id: path, imported: true })
}

async function importFiles(event) {
  const picked = [...event.target.files]
  event.target.value = ''
  if (!picked.length) return
  importing = true
  updateControls()
  ui['file-status'].textContent = 'Adding files…'

  const decoder = new TextDecoder('utf-8', { fatal: true })
  const added = []
  const errors = []
  for (const file of picked) {
    try {
      const path = importPath(file.name, sources)
      const text = decoder.decode(await file.arrayBuffer())
      if (text.includes('\0')) throw new Error('Expected a UTF-8 text file')
      const notebook = isNotebook(path) ? parseNotebook(path, text) : null
      if (database) await storeFile(database, path, text)
      registerImportedFile(path, text, notebook)
      added.push(path)
    } catch (error) {
      errors.push(`${file.name}: ${error.message}`)
    }
  }

  const status = added.length ? `Added ${added.length} ${added.length === 1 ? 'file' : 'files'}` +
    (database ? '.' : ' for this tab.') : ''
  ui['file-status'].textContent = [status, ...errors].filter(Boolean).join(' ')
  importing = false
  fileBrowser.render()
  updateControls()
  const notebookPath = added.find(isNotebook)
  if (notebookPath) openNotebook(notebookPath)
}

const dataEditor = mountDataEditor(ui['data-pane'], sources, async (path, text) => {
  if (!database) return false
  await storeFile(database, path, text, { replace: true })
  return true
})
const fileBrowser = mountFiles(ui['file-list'], sources, path => {
  openFile(path)
  ui['toggle-files'].setAttribute('aria-expanded', 'false')
  // A file can be selected from the sticky index far down a notebook.
  if (ui.content.getBoundingClientRect().top < 0) window.scrollTo(0, 0)
})
ui['file-root'].textContent = notebookRoot
ui['add-files'].addEventListener('click', () => ui['import-files'].click())
ui['import-files'].addEventListener('change', importFiles)
ui['download-notebook'].addEventListener('click', () => {
  const source = sources.get(current.path)
  const text = hasNotebookEdits() ? exportNotebook(source, drafts.cells[current.id]) : source
  downloadFile(current.path, text)
})
ui['download-file'].addEventListener('click', () => {
  downloadFile(dataEditor.path, sources.get(dataEditor.path))
})

const restoreDialog = ui['restore-dialog']
ui['restore-notebook'].addEventListener('click', () => {
  // Escape can close a dialog without updating its previous return value.
  restoreDialog.returnValue = ''
  restoreDialog.showModal()
})
restoreDialog.addEventListener('close', async () => {
  if (restoreDialog.returnValue !== 'restore') return
  delete drafts.cells[current.id]
  persistDrafts()
  showNotebook(current)
  await resetKernel()
  ui['file-status'].textContent = `Restored ${current.title}.`
  ui['run-all'].focus()
})

async function startWorkspace() {
  try {
    database = await openBrowserStorage()
    for (const { path, text } of await storedFiles(database)) {
      const notebook = isNotebook(path) ? parseNotebook(path, text) : null
      registerImportedFile(path, text, notebook)
    }
  } catch {
    database?.close()
    database = undefined
    ui['file-status'].textContent = 'Browser storage unavailable. Added files will last for this tab.'
  }

  fileBrowser.render()
  const requested = new URLSearchParams(location.search).get('notebook')
  const example = [...notebooks.values()].find(({ id, imported }) => !imported && id === requested)
  const notebook = example ?? [...notebooks.values()].find(({ id }) => id === drafts.active) ??
    notebooks.get(`${notebookRoot}/notebooks/stock-market.ipynb`)
  showNotebook(notebook)
  // Opening a shared example link must not run code or start downloads.
  if (example || drafts.active) withKernel(async () => {}, 'Starting Monty')
  else runCells(cells)
}

for (const [selector, name] of [
  ['#run-all .cap', 'play'], ['#restart .cap', 'restart'], ['#restore-notebook .cap', 'rewind'],
  ['#add-cell', 'plus'], ['#docs-link', 'book'],
  ['#add-files', 'plus'], ['#download-file', 'download'], ['#download-notebook', 'download'],
]) {
  document.querySelector(selector).prepend(icon(name))
}
ui['toggle-files'].addEventListener('click', (event) => {
  const button = event.currentTarget
  button.setAttribute('aria-expanded', button.getAttribute('aria-expanded') !== 'true')
})

ui['run-all'].addEventListener('click', () => runCells(cells, true))
ui.restart.addEventListener('click', resetKernel)
ui['add-cell'].addEventListener('click', () => {
  const cell = addCell()
  saveDrafts()
  updateControls()
  cell.editor.focus()
})
document.addEventListener('appearancechange', ({ detail: dark }) => {
  for (const cell of cells) {
    cell.editor?.dispatch({ effects: editorTheme.reconfigure(dark ? darkEditor : []) })
    // Canvas colors are resolved when the chart draws.
    cell.chart?.update('none')
  }
})
startWorkspace()
