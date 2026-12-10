import { Compartment, EditorState } from '@codemirror/state'
import { indentWithTab } from '@codemirror/commands'
import { HighlightStyle, syntaxHighlighting } from '@codemirror/language'
import { python } from '@codemirror/lang-python'
import { EditorView, keymap, lineNumbers } from '@codemirror/view'
import { tags } from '@lezer/highlight'
import { minimalSetup } from 'codemirror'
import stockPrices from '../data/dow_jones_2011.csv?raw'
import irisData from '../data/iris.csv?raw'
import { drawPlot } from './charts.js'
import { mountFileViewer } from './files.js'
import { createKernel, framePreview, notebookRoot } from './kernel.js'
import plotSource from './notebook_plot.py?raw'
import { notebooks } from './notebooks.js'
import './style.css'

const sourceFiles = import.meta.glob('../../src/piko/*.py', { eager: true, import: 'default', query: '?raw' })
const sources = new Map(Object.entries(sourceFiles).map(([path, code]) => [path.replace('../../src', notebookRoot), code]))
sources.set(`${notebookRoot}/notebook_plot.py`, plotSource)
sources.set(`${notebookRoot}/dow_jones_2011.csv`, stockPrices)
sources.set(`${notebookRoot}/iris.csv`, irisData)
const storageKey = 'piko-notebook-v1'
const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map((node) => [node.id, node]))
const icons = {
  brand: '<path d="M4 13V6l8-3 8 3v7l-8 7-8-7Z"/><path d="m4 6 8 4 8-4m-8 4v10"/>',
  chart: '<path d="M4 4v16h16M8 16v-4m4 4V8m4 8v-6"/>',
  scatter: '<path d="M4 4v16h16"/><circle cx="9" cy="15" r="1"/><circle cx="12" cy="9" r="1"/><circle cx="17" cy="12" r="1"/><circle cx="18" cy="6" r="1"/>',
  receipt: '<path d="M6 3h12v18l-3-2-3 2-3-2-3 2V3Z M9 8h6m-6 4h6"/>',
  spark: '<path d="M12 2l2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5L12 2Z"/>',
  play: '<path d="m9 5 11 7-11 7V5Z" fill="currentColor" stroke="none"/>',
  restart: '<path d="M4 12a8 8 0 1 1 2.4 5.7M4 5v7h7"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  book: '<path d="M4 5h6a2 2 0 0 1 2 2v13a2 2 0 0 0-2-2H4V5Zm16 0h-6a2 2 0 0 0-2 2v13a2 2 0 0 1 2-2h6V5Z"/>',
  folder: '<path d="M3 19V5h6l2 3h10v11H3Z"/>',
}
const editable = new Compartment()
const editorTheme = new Compartment()
const darkMode = matchMedia('(prefers-color-scheme: dark)')
const darkEditor = EditorView.theme({}, { dark: true })
const highlighting = HighlightStyle.define([
  { tag: [tags.keyword, tags.controlKeyword, tags.operatorKeyword], color: 'var(--syntax-keyword)' },
  { tag: [tags.string, tags.special(tags.string)], color: 'var(--syntax-string)' },
  { tag: [tags.number, tags.bool, tags.null], color: 'var(--syntax-literal)' },
  { tag: tags.comment, color: 'var(--syntax-comment)', fontStyle: 'italic' },
  { tag: [tags.function(tags.definition(tags.variableName)), tags.function(tags.propertyName)], color: 'var(--syntax-function)' },
])
let drafts = loadDrafts()
let current = notebooks.find(({ id }) => id === drafts.active) ?? notebooks[0]
let cells = []
let kernel
let busy = false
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
  drafts.cells[current.id] = cells.map(({ title, editor }) => ({ title, code: editor.state.doc.toString() }))
  try {
    localStorage.setItem(storageKey, JSON.stringify(drafts))
  } catch {
    // Keep edits in this tab when storage is disabled or full.
  }
}

function setStatus(state, label) {
  ui.runtime.dataset.state = state
  ui.runtime.textContent = label
  ui.runtime.removeAttribute('title')
}

function updateControls() {
  ui['run-all'].disabled = busy || !kernel || !cells.length
  ui.restart.disabled = busy
  ui['add-cell'].disabled = busy
  for (const button of ui.examples.querySelectorAll('button')) button.disabled = busy
  for (const cell of cells) {
    cell.run.disabled = busy || !kernel
    cell.remove.disabled = busy
    cell.editor.dispatch({ effects: editable.reconfigure(EditorView.editable.of(!busy)) })
  }
}

function renderNavigation() {
  ui.examples.replaceChildren(...notebooks.map((notebook) => {
    const button = element('button', 'example')
    button.type = 'button'
    if (notebook === current) button.setAttribute('aria-current', 'true')
    const label = element('span', 'example-label')
    label.append(element('strong', '', notebook.title), element('span', 'example-topic', notebook.topic))
    button.append(icon(notebook.icon), label)
    button.addEventListener('click', () => {
      if (notebook === current) return
      saveDrafts()
      showNotebook(notebook)
      saveDrafts()
      resetKernel()
    })
    return button
  }))
}

function showNotebook(notebook) {
  for (const cell of cells) {
    cell.chart?.destroy()
    cell.editor.destroy()
  }
  ui.cells.replaceChildren()
  cells = []
  current = notebook
  ui['notebook-title'].textContent = notebook.title
  ui['notebook-description'].textContent = notebook.description
  const saved = drafts.cells[notebook.id]
  const entries = Array.isArray(saved) && saved.every((cell) =>
    typeof cell?.title === 'string' && typeof cell.code === 'string',
  ) ? saved : notebook.cells
  for (const entry of entries) addCell(entry)
  renderNavigation()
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

function addCell({ title = 'Code', code = '' } = {}) {
  const cell = {
    title,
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
        minimalSetup, lineNumbers(), python(), syntaxHighlighting(highlighting), EditorView.lineWrapping,
        editorTheme.of(darkMode.matches ? darkEditor : []),
        EditorView.contentAttributes.of({ 'aria-label': `Python code: ${title}` }),
        editable.of(EditorView.editable.of(!busy)),
        EditorView.updateListener.of(({ docChanged }) => {
          if (docChanged) {
            saveDrafts()
            cell.output.classList.toggle('edited', cell.editor.state.doc.toString() !== cell.executedCode)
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
  if (value.__monty_type__) return String(value.value ?? value.__monty_type__)
  return Object.prototype.toString.call(value)
}

function renderFrame({ height, width, columns, rows }) {
  const wrapper = element('div', 'frame')
  const caption = element('div', 'frame-caption')
  caption.append(
    element('strong', '', 'DataFrame'),
    element('span', '', `${height} ${height === 1 ? 'row' : 'rows'} × ${width} ${width === 1 ? 'column' : 'columns'}`),
  )
  wrapper.append(caption)
  if (!width) return wrapper
  wrapper.append(renderTable(columns, rows, 'DataFrame values'))
  if (rows.length < height) wrapper.append(element('p', 'frame-note', `Showing the first ${rows.length} rows`))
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
  details.append(element('summary', '', 'View chart data'), renderTable(columns, rows, 'Chart data'))
  wrapper.append(element('figcaption', '', plot.title), chartArea, details)
  cell.output.append(wrapper)
  cell.chart = drawPlot(canvas, plot)
}

function renderResult(cell, { value, printed, error, elapsed }) {
  const output = cell.output
  cell.chart?.destroy()
  cell.chart = undefined
  output.hidden = false
  output.classList.remove('edited')
  const status = element('div', `output-status${error ? ' failed' : ''}`)
  status.append(element('strong', '', error ? 'Error' : 'Output'), element('span', '', `${Math.round(elapsed)} ms`))
  status.append(element('span', 'edited-label', 'Code edited since run'))
  output.replaceChildren(status)
  if (printed) output.append(element('pre', 'stdout', printed))
  if (error) {
    output.append(element('pre', 'error-text', typeof error.display === 'function' ? error.display('traceback') : String(error)))
  } else if (value?.name === '_NotebookPlot') {
    renderPlot(cell, value.attributes)
  } else if (value !== null) {
    const frame = framePreview(value)
    output.append(frame ? renderFrame(frame) : element('pre', 'value', textValue(value, 0, true)))
  } else if (!printed) {
    output.append(element('p', 'no-output', 'Cell completed'))
  }
}

function clearOutputs() {
  execution = 0
  for (const cell of cells) {
    cell.chart?.destroy()
    cell.chart = undefined
    cell.marker.textContent = '[ ]'
    cell.output.hidden = true
    cell.output.replaceChildren()
  }
}

async function withKernel(task, label = 'Running') {
  if (busy) return
  busy = true
  updateControls()
  setStatus('loading', label)
  try {
    if (!kernel) kernel = await createKernel(sources)
    await task()
    setStatus('ready', 'Monty ready')
  } catch (error) {
    setStatus('error', 'Kernel unavailable')
    ui.runtime.title = String(error)
    if (kernel) {
      await kernel.close().catch(() => {})
      kernel = undefined
    }
  } finally {
    busy = false
    updateControls()
  }
}

function resetKernel() {
  return withKernel(async () => {
    await kernel.restart()
    clearOutputs()
  }, 'Restarting Monty')
}

function runCells(selection, fresh = false) {
  return withKernel(async () => {
    if (fresh) {
      await kernel.restart()
      clearOutputs()
    }
    for (const cell of selection) {
      cell.marker.textContent = '[*]'
      cell.executedCode = cell.editor.state.doc.toString()
      const result = await kernel.run(cell.executedCode)
      cell.marker.textContent = `[${++execution}]`
      renderResult(cell, result)
      if (result.error) break
    }
  })
}

for (const [selector, name] of [
  ['.brand-icon', 'brand'], ['#run-all', 'play'], ['#restart', 'restart'], ['#add-cell', 'plus'], ['#docs-link', 'book'],
  ['#open-files', 'folder'],
]) {
  document.querySelector(selector).prepend(icon(name))
}
mountFileViewer(ui['open-files'], ui['file-viewer'], sources, notebookRoot)
ui['run-all'].addEventListener('click', () => runCells(cells, true))
ui.restart.addEventListener('click', resetKernel)
ui['add-cell'].addEventListener('click', () => {
  const cell = addCell()
  saveDrafts()
  updateControls()
  cell.editor.focus()
})
darkMode.addEventListener('change', ({ matches }) => {
  for (const cell of cells) {
    cell.editor.dispatch({ effects: editorTheme.reconfigure(matches ? darkEditor : []) })
    // Canvas colors are resolved when the chart draws.
    cell.chart?.update('none')
  }
})
showNotebook(current)
if (drafts.active) {
  withKernel(async () => {}, 'Starting Monty')
} else {
  runCells(cells)
}
