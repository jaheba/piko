const systemScheme = matchMedia('(prefers-color-scheme: dark)')
const preferenceKey = 'piko-appearance'
let preference = 'system'

function updateAppearance() {
  const dark = preference === 'system' ? systemScheme.matches : preference === 'dark'
  const root = document.documentElement
  for (const radio of document.querySelectorAll('.picker input')) {
    radio.checked = radio.value === preference
  }

  if (root.classList.contains('dark') === dark) return
  root.classList.toggle('dark', dark)
  document.dispatchEvent(new CustomEvent('appearancechange', { detail: dark }))
}

function readPreference() {
  try {
    const saved = localStorage.getItem(preferenceKey)
    preference = saved === 'light' || saved === 'dark' ? saved : 'system'
  } catch {}
  updateAppearance()
}

// Set the scheme before first paint, including when restoring a cached page.
readPreference()
window.addEventListener('pageshow', readPreference)
window.addEventListener('storage', event => {
  if (event.key === preferenceKey || event.key === null) readPreference()
})
systemScheme.addEventListener('change', updateAppearance)
document.addEventListener('DOMContentLoaded', () => {
  updateAppearance()
  const picker = document.querySelector('.picker')
  if (!picker) return
  const track = picker.querySelector('.track')
  const positions = picker.querySelectorAll('input')

  function save() {
    try { localStorage.setItem(preferenceKey, preference) } catch {}
  }

  picker.addEventListener('change', event => {
    preference = event.target.value
    updateAppearance()
    save()
  })

  // Preview each stop during the slide. Only persist the final position.
  function slide(event) {
    const { left, width } = track.getBoundingClientRect()
    const index = Math.floor((event.clientX - left) / width * positions.length)
    const next = positions[Math.max(0, Math.min(positions.length - 1, index))]
    if (preference === next.value) return
    preference = next.value
    updateAppearance()
  }

  track.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return
    track.setPointerCapture(event.pointerId)
    slide(event)
  })
  track.addEventListener('pointermove', event => {
    if (track.hasPointerCapture(event.pointerId)) slide(event)
  })
  track.addEventListener('pointerup', event => {
    if (!track.hasPointerCapture(event.pointerId)) return
    slide(event)
    save()
  })
  track.addEventListener('pointercancel', readPreference)
})
