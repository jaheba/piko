import { Compartment, EditorState } from '@codemirror/state'
import { EditorView, lineNumbers } from '@codemirror/view'
import { minimalSetup } from 'codemirror'
import { bindPathCopy } from './files.js'

export function mountDataEditor(pane, files, persist, darkMode) {
  const title = pane.querySelector('#data-title')
  const pathLabel = pane.querySelector('#data-path')
  const parent = pane.querySelector('#data-editor')
  const status = pane.querySelector('#data-status')
  const copy = pane.querySelector('#copy-data-path')
  const theme = new Compartment()
  const darkEditor = EditorView.theme({}, { dark: true })
  const pending = new Map()
  const messages = new Map()
  let path
  let editor

  function setStatus(file, message) {
    messages.set(file, message)
    if (path === file) status.textContent = message
  }

  async function save(file, text) {
    // Update the same map the running notebook uses, then persist the latest edit.
    files.set(file, text)
    setStatus(file, 'Saving…')
    const queued = pending.get(file)
    if (queued) {
      queued.text = text
      return
    }

    const job = { text }
    pending.set(file, job)
    let written
    do {
      written = job.text
      let message
      try {
        message = await persist(file, written) ? 'Saved in this browser' : 'Saved for this tab'
      } catch {
        message = 'Could not save to browser storage. Edits are available for this tab.'
      }
      if (written === job.text) setStatus(file, message)
    } while (written !== job.text)
    pending.delete(file)
  }

  bindPathCopy(copy, () => path)
  darkMode.addEventListener('change', ({ matches }) => {
    editor?.dispatch({ effects: theme.reconfigure(matches ? darkEditor : []) })
  })

  return {
    get path() { return path },
    open(file) {
      if (path === file) return
      editor?.destroy()
      path = file
      const text = files.get(file)
      const name = file.slice(file.lastIndexOf('/') + 1)
      const lineBreak = text.match(/\r\n|\n|\r/)?.[0] ?? '\n'
      title.textContent = name
      pathLabel.textContent = file
      status.textContent = messages.get(file) ?? ''
      copy.textContent = 'Copy path'
      pane.hidden = false
      editor = new EditorView({
        parent,
        state: EditorState.create({
          doc: text,
          extensions: [
            minimalSetup, lineNumbers(),
            theme.of(darkMode.matches ? darkEditor : []),
            EditorView.contentAttributes.of({ 'aria-label': `Edit ${name}` }),
            EditorView.updateListener.of(({ docChanged, state }) => {
              if (docChanged) save(file, state.doc.sliceString(0, state.doc.length, lineBreak))
            }),
          ],
        }),
      })
    },
    close() {
      editor?.destroy()
      editor = undefined
      path = undefined
      pane.hidden = true
    },
  }
}
