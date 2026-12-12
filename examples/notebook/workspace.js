export const notebookRoot = '/workspace'

export function isNotebook(path) {
  return path.toLowerCase().endsWith('.ipynb')
}

export function parseNotebook(path, text) {
  const notebook = JSON.parse(text)
  if (notebook?.nbformat !== 4 || !Array.isArray(notebook.cells)) {
    throw new Error('Expected a Jupyter notebook in nbformat 4')
  }

  const id = path.slice(path.lastIndexOf('/') + 1, -6)
  const metadata = notebook.metadata?.piko
  const cells = notebook.cells.map((cell, index) => {
    const source = cell?.source
    const code = typeof source === 'string' ? source :
      Array.isArray(source) && source.every((line) => typeof line === 'string') ? source.join('') : null
    if (code === null) throw new Error(`Cell ${index + 1} has an invalid source`)
    const executable = cell.cell_type === 'code'
    const title = cell.metadata?.piko?.title
    return {
      type: executable ? 'code' : 'text',
      title: typeof title === 'string' ? title : `Cell ${index + 1}`,
      code,
      sourceIndex: index,
    }
  })
  return {
    id, path, cells,
    title: typeof metadata?.title === 'string' ? metadata.title : id,
    description: typeof metadata?.description === 'string' ? metadata.description : '',
  }
}

export function exportNotebook(source, cells) {
  const notebook = JSON.parse(source)
  notebook.metadata ??= {}
  notebook.nbformat_minor ??= 5
  const ids = new Set(notebook.cells.map(cell => cell.id))
  let nextId = 1

  notebook.cells = cells.map(({ type, title, code, sourceIndex }) => {
    // Deleting an earlier cell changes its position, but not its original metadata.
    const original = notebook.cells[sourceIndex]
    const cell = original ? { ...original } : {
      cell_type: type === 'text' ? 'markdown' : 'code',
      metadata: { piko: { title } },
    }
    cell.metadata ??= {}
    cell.source = code
    if (notebook.nbformat_minor >= 5 && !cell.id) {
      while (ids.has(`piko-${nextId}`)) nextId++
      cell.id = `piko-${nextId++}`
    }

    // Imported results can be stale after an edit, even in a later unchanged cell.
    if (cell.cell_type === 'code') {
      cell.execution_count = null
      cell.outputs = []
    }
    return cell
  })
  return JSON.stringify(notebook, null, 2) + '\n'
}

export function importPath(filename, files) {
  const name = filename.replace(/[\\/\u0000]/g, '_')
  const notebook = isNotebook(name)
  const folder = notebook ? 'notebooks' : 'data'
  const dot = name.lastIndexOf('.')
  const base = dot > 0 ? name.slice(0, dot) : name
  const extension = dot > 0 ? name.slice(dot) : ''
  let path = `${notebookRoot}/${folder}/${name}`
  for (let suffix = 2; files.has(path); suffix++) {
    path = `${notebookRoot}/${folder}/${base} (${suffix})${extension}`
  }
  return path
}

export function openBrowserStorage() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('piko-notebook-workspace', 1)
    request.onupgradeneeded = () => request.result.createObjectStore('files', { keyPath: 'path' })
    request.onerror = () => reject(request.error)
    request.onsuccess = () => resolve(request.result)
  })
}

export function storedFiles(database) {
  return new Promise((resolve, reject) => {
    const request = database.transaction('files').objectStore('files').getAll()
    request.onerror = () => reject(request.error)
    request.onsuccess = () => resolve(request.result)
  })
}

export function storeFile(database, path, text, { replace = false } = {}) {
  return new Promise((resolve, reject) => {
    const transaction = database.transaction('files', 'readwrite')
    transaction.onabort = () => reject(transaction.error)
    transaction.oncomplete = resolve
    const store = transaction.objectStore('files')
    if (replace) store.put({ path, text })
    else store.add({ path, text })
  })
}
