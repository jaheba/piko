const header = document.querySelector('.site-header')
function updateHeader() {
  // Separate thresholds prevent small scroll reversals from flipping the panel.
  if (scrollY > 60) header.classList.add('compact')
  else if (scrollY < 12) header.classList.remove('compact')
}
window.addEventListener('scroll', updateHeader, { passive: true })
window.addEventListener('pageshow', updateHeader)
updateHeader()

const menu = document.querySelector('.menu')
menu.onclick = () => menu.setAttribute('aria-expanded',menu.getAttribute('aria-expanded') !== 'true')
function closeMenu(event) {
  if (!event.target.closest('.menu, #sections')) menu.setAttribute('aria-expanded', 'false')
}
document.addEventListener('pointerdown', closeMenu)
document.addEventListener('focusin', closeMenu)
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true' && !document.querySelector('dialog[open]')) {
    menu.setAttribute('aria-expanded', 'false')
    menu.focus()
  }
})

const sidebar = document.querySelector('.chapter aside details')
if (sidebar) {
  const narrow = matchMedia('(max-width:760px)')
  const size = () => sidebar.open = !narrow.matches
  size()
  narrow.addEventListener('change',size)
  const links = [...sidebar.querySelectorAll('a')]
  sidebar.addEventListener('click', event => {
    if (narrow.matches && event.target.closest('a')) sidebar.open = false
  })
  const sections = links.map(a=>document.getElementById(a.hash.slice(1)))
  let active
  function locate() {
    const top = header.getBoundingClientRect().bottom + 65
    const next = links[Math.max(0, sections.findLastIndex(h => h && h.getBoundingClientRect().top <= top))]
    if (!next || next===active) return
    active?.removeAttribute('aria-current')
    active = next
    next.setAttribute('aria-current','location')
    const group = next.closest('.sub') ?? next.nextElementSibling
    for (const sub of sidebar.querySelectorAll('.sub')) sub.classList.toggle('active',sub===group)
    if (!narrow.matches && (next.offsetTop>sidebar.scrollTop+sidebar.clientHeight-50 || next.offsetTop<sidebar.scrollTop)) {
      sidebar.scrollTop=Math.max(0,next.offsetTop-sidebar.clientHeight/2)
    }
  }
  window.addEventListener('scroll',locate,{passive:true})
  locate()
}
for (const el of document.querySelectorAll('.chapter table')) {
  const div=document.createElement('div')
  div.className='scroll'
  el.before(div)
  div.append(el)
}
for (const block of document.querySelectorAll('.highlight')) {
  const copy=document.createElement('button')
  copy.className='copy'
  copy.textContent='Copy'
  copy.onclick=async()=>{
    try {
      await navigator.clipboard.writeText(block.querySelector('code').textContent)
      copy.textContent='Copied'
    } catch {copy.textContent='Copy failed'}
    setTimeout(()=>copy.textContent='Copy',1400)
  }
  block.append(copy)
}
const dialog=document.querySelector('#site-search')
const search=dialog.querySelector('input')
const results=document.querySelector('#results')
let index
async function openSearch() {
  menu.setAttribute('aria-expanded', 'false')
  dialog.showModal()
  search.focus()
  if (!index) {
    try {
      const response=await fetch(document.body.dataset.root+'search/search_index.json')
      index=(await response.json()).docs
    } catch {results.textContent='Search index unavailable.';return}
  }
  search.oninput()
}
document.querySelector('.search').onclick=openSearch
document.addEventListener('keydown',e=>{
  // A slash is also valid code and text in the notebook.
  if (e.defaultPrevented || e.target.isContentEditable || e.target.closest('input,textarea,select,dialog') || document.querySelector('dialog[open]')) return
  if(e.key==='/'&&!e.metaKey&&!e.ctrlKey&&!e.altKey) {
    e.preventDefault()
    openSearch()
  }
})
search.oninput=()=>{
  if (!index) return
  const query=search.value.toLowerCase().trim()
  results.replaceChildren()
  const matches=index.filter(d=>query ? (d.title+' '+d.text).toLowerCase().includes(query) : !d.location.includes('#'))
  matches.sort((a,b)=>Number(b.title.toLowerCase().includes(query))-Number(a.title.toLowerCase().includes(query)))
  for(const item of matches.slice(0,18)){
    const a=document.createElement('a')
    a.href=document.body.dataset.root+item.location
    a.textContent=item.title.replaceAll('¶','')
    a.onclick=()=>dialog.close()
    results.append(a)
  }
  if (!matches.length) results.textContent='No matches.'
}

function setupLesson(lesson) {
  const keys = lesson.querySelectorAll('[data-key]')
  const input = lesson.querySelectorAll('.input-data tbody tr')
  const output = lesson.querySelectorAll('.answer tbody tr')
  const expression = lesson.querySelector('.query .hll')
  const sum = expression.cloneNode(true)
  const count = expression.cloneNode(false)
  count.textContent = '    file_count=pk.len()\n'

  for (const row of [...input, ...output]) row.dataset.satellite = row.cells[0].textContent

  function compare(key) {
    const bySize = key === 'size'
    for (const button of keys) button.setAttribute('aria-pressed', button.dataset.key === key)
    lesson.querySelector('.query .hll').replaceWith(bySize ? sum : count)
    lesson.querySelector('#measure').textContent = bySize ? 'total_mb' : 'file_count'
    for (const finding of lesson.querySelectorAll('.finding')) finding.hidden = finding.dataset.keyResult !== key

    // The preview uses the visible input rows, without loading the notebook runtime.
    const totals = new Map()
    for (const row of input) {
      const satellite = row.dataset.satellite
      const value = bySize ? Number(row.cells[1].textContent) : 1
      totals.set(satellite, (totals.get(satellite) ?? 0) + value)
    }
    const maximum = Math.max(...totals.values())
    for (const row of output) {
      const value = totals.get(row.dataset.satellite)
      row.cells[1].textContent = value
      row.style.setProperty('--amount', 100 * value / maximum + '%')
    }
  }

  for (const button of keys) button.addEventListener('click', () => compare(button.dataset.key))
  compare('size')
}

const lesson = document.querySelector('.lesson')
if (lesson) setupLesson(lesson)
