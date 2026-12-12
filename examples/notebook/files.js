import { isNotebook, notebookRoot } from './workspace.js'

function fileTree(paths) {
  const tree = new Map([['notebooks', new Map()], ['data', new Map()]])
  for (const path of paths) {
    const parts = path.slice(notebookRoot.length + 1).split('/')
    const name = parts.pop()
    let folder = tree
    for (const part of parts) {
      if (!folder.has(part)) folder.set(part, new Map())
      folder = folder.get(part)
    }
    folder.set(name, path)
  }
  return tree
}

export function bindPathCopy(button, getPath) {
  button.addEventListener('click', async () => {
    const path = getPath()
    let label = 'Copied'
    try {
      await navigator.clipboard.writeText(path)
    } catch {
      label = 'Copy failed'
    }
    if (path === getPath()) button.textContent = label
  })
}

export function mountFiles(list, dialog, files, openNotebook, openDataFile) {
  const pathLabel = dialog.querySelector('#file-path')
  const content = dialog.querySelector('#file-content')
  const previewNote = dialog.querySelector('#file-preview-note')
  const copy = dialog.querySelector('#copy-file-path')
  const expanded = new Set([`${notebookRoot}/notebooks`, `${notebookRoot}/data`])

  function preview(path) {
    const text = files.get(path)
    const limit = 100_000
    pathLabel.textContent = path
    content.textContent = text.slice(0, limit)
    previewNote.textContent = text.length > limit ? 'Previewing the first 100,000 characters' : 'Read-only preview'
    copy.textContent = 'Copy path'
    dialog.showModal()
    content.parentElement.scrollTo(0, 0)
  }

  function renderEntries(entries, parent) {
    const items = document.createElement('ul')
    // Keep subfolders together above files without changing their relative order.
    const foldersFirst = [...entries].sort(([, a], [, b]) => (b instanceof Map) - (a instanceof Map))
    for (const [name, entry] of foldersFirst) {
      const item = document.createElement('li')
      if (typeof entry === 'string') {
        const button = document.createElement('button')
        const open = isNotebook(entry) ? openNotebook :
          entry.startsWith(`${notebookRoot}/data/`) ? openDataFile : null
        button.type = 'button'
        button.className = 'file-entry'
        button.dataset.path = entry
        if (open) button.dataset.editor = ''
        button.textContent = name
        button.addEventListener('click', () => (open ?? preview)(entry))
        item.append(button)
      } else {
        const directory = document.createElement('details')
        const summary = document.createElement('summary')
        const path = `${parent}/${name}`
        const children = renderEntries(entry, path)
        const count = document.createElement('small')
        const total = children.querySelectorAll('button').length
        count.textContent = total
        count.setAttribute('aria-label', `${total} ${total === 1 ? 'file' : 'files'}`)
        summary.textContent = name + '/'
        summary.append(count)
        directory.open = expanded.has(path)
        directory.addEventListener('toggle', () => {
          if (!directory.open) {
            expanded.delete(path)
            return
          }
          // Restoring open folders during render also fires toggle.
          if (expanded.has(path)) return
          expanded.add(path)

          // Reveal the contents without scrolling the notebook or hiding the folder name.
          const folder = directory.getBoundingClientRect()
          const viewport = list.getBoundingClientRect()
          if (folder.bottom > viewport.bottom) {
            list.scrollTop += Math.min(folder.bottom - viewport.bottom, folder.top - viewport.top)
          }
        })
        directory.append(summary, children)
        item.append(directory)
      }
      items.append(item)
    }
    return items
  }

  bindPathCopy(copy, () => pathLabel.textContent)

  return {
    render() {
      const paths = [...files.keys()].sort()
      list.replaceChildren(renderEntries(fileTree(paths), notebookRoot))
    },
    select(path, busy) {
      for (const button of list.querySelectorAll('[data-editor]')) {
        if (button.dataset.path === path) button.setAttribute('aria-current', 'page')
        else button.removeAttribute('aria-current')
        button.disabled = busy
      }
    },
  }
}
