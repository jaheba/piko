function animateOrbits(figure) {
  const button = figure.querySelector('.orbit-toggle')
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)')
  const markers = []

  // Project uniform circular motion onto each tilted ellipse. The starting
  // positions in the SVG keep the two groups apart at the crossings.
  for (const track of figure.querySelectorAll('ellipse')) {
    const rx = track.rx.baseVal.value
    const ry = track.ry.baseVal.value
    for (const marker of track.parentElement.querySelectorAll('circle, use')) {
      const x = (marker.cx ?? marker.x).baseVal
      const y = (marker.cy ?? marker.y).baseVal
      const phase = Math.atan2(y.value / ry, x.value / rx)
      markers.push({ x, y, rx, ry, phase })
    }
  }

  const period = 20000
  let elapsed = 0
  let previous
  let frame
  let paused = reducedMotion.matches
  let visible = false

  function tick(now) {
    elapsed = (elapsed + now - (previous ?? now)) % period
    previous = now
    const angle = 2 * Math.PI * elapsed / period
    for (const { x, y, rx, ry, phase } of markers) {
      x.value = rx * Math.cos(angle + phase)
      y.value = ry * Math.sin(angle + phase)
    }
    frame = requestAnimationFrame(tick)
  }

  function update() {
    cancelAnimationFrame(frame)
    previous = undefined
    if (visible && !paused && !document.hidden) frame = requestAnimationFrame(tick)
    button.toggleAttribute('data-paused', paused)
    button.ariaLabel = paused ? 'Play satellite animation' : 'Pause satellite animation'
  }

  button.hidden = false
  button.addEventListener('click', () => {
    paused = !paused
    update()
  })
  reducedMotion.addEventListener('change', () => {
    paused = reducedMotion.matches
    update()
  })
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    update()
  })
  observer.observe(figure)
  document.addEventListener('visibilitychange', update)
  update()
}

const orbits = document.querySelector('.orbits')
if (orbits) animateOrbits(orbits)
