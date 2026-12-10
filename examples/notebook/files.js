function fileTree(paths, root) {
  const tree = new Map()
  for (const path of paths) {
    const parts = path.slice(root.length + 1).split('/')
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

export function mountFileViewer(trigger, dialog, files, root) {
  const list = dialog.querySelector('#file-list')
  const pathLabel = dialog.querySelector('#file-path')
  const content = dialog.querySelector('#file-content')
  const copy = dialog.querySelector('#copy-file-path')
  const paths = [...files.keys()].sort()
  dialog.querySelector('.file-root').textContent = root
  let selectedButton

  function select(button, path) {
    selectedButton?.removeAttribute('aria-current')
    selectedButton = button
    button.setAttribute('aria-current', 'true')
    pathLabel.textContent = path
    content.textContent = files.get(path)
    content.parentElement.scrollTo(0, 0)
    copy.textContent = 'Copy path'
  }

  function renderEntries(entries) {
    const items = document.createElement('ul')
    for (const [name, entry] of entries) {
      const item = document.createElement('li')
      if (typeof entry === 'string') {
        const button = document.createElement('button')
        button.type = 'button'
        button.className = 'file-entry'
        button.textContent = name
        button.addEventListener('click', () => select(button, entry))
        item.append(button)
        if (entry === paths[0]) select(button, entry)
      } else {
        const directory = document.createElement('details')
        const summary = document.createElement('summary')
        summary.textContent = name
        directory.append(summary, renderEntries(entry))
        item.append(directory)
      }
      items.append(item)
    }
    return items
  }

  list.append(renderEntries(fileTree(paths, root)))
  trigger.addEventListener('click', () => dialog.showModal())
  copy.addEventListener('click', async () => {
    const path = pathLabel.textContent
    let label = 'Copied'
    try {
      await navigator.clipboard.writeText(path)
    } catch {
      label = 'Copy failed'
    }
    if (path === pathLabel.textContent) copy.textContent = label
  })
}
