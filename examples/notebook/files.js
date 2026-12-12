import { notebookRoot } from './workspace.js'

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

export function downloadFile(path, text) {
  const link = document.createElement('a')
  link.download = path.slice(path.lastIndexOf('/') + 1)
  link.href = URL.createObjectURL(new Blob([text], { type: 'application/octet-stream' }))
  link.click()
  // Keep the URL valid until the browser has started reading the download.
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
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

export function mountFiles(list, files, openFile) {
  const expanded = new Set([`${notebookRoot}/notebooks`, `${notebookRoot}/data`])

  function renderEntries(entries, parent) {
    const items = document.createElement('ul')
    // Keep subfolders together above files without changing their relative order.
    const foldersFirst = [...entries].sort(([, a], [, b]) => (b instanceof Map) - (a instanceof Map))
    for (const [name, entry] of foldersFirst) {
      const item = document.createElement('li')
      if (typeof entry === 'string') {
        const button = document.createElement('button')
        button.type = 'button'
        button.className = 'file-entry'
        button.dataset.path = entry
        button.textContent = name
        button.addEventListener('click', () => openFile(entry))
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

  return {
    render() {
      const paths = [...files.keys()].sort()
      list.replaceChildren(renderEntries(fileTree(paths), notebookRoot))
    },
    select(path, busy) {
      for (const button of list.querySelectorAll('.file-entry')) {
        if (button.dataset.path === path) button.setAttribute('aria-current', 'page')
        else button.removeAttribute('aria-current')
        button.disabled = busy
      }
    },
  }
}
