import '@pydantic/monty/wasm/worker'

// Monty's worker entry hides the WASM instance. Observe its creation only
// inside this dedicated worker, then restore the native loader immediately.
const instantiate = WebAssembly.instantiate
WebAssembly.instantiate = async (...args) => {
  const result = await instantiate(...args)
  const memory = (result.instance ?? result).exports.memory
  if (memory instanceof WebAssembly.Memory) {
    WebAssembly.instantiate = instantiate
    trackMemory(memory)
  }
  return result
}

function trackMemory(memory) {
  let previous = 0
  let pending = false
  function sample() {
    pending = false
    // Growth replaces the buffer. This includes reusable space, unlike the
    // allocator's live Python memory counter used for the execution limit.
    const bytes = memory.buffer.byteLength
    if (bytes === previous) return
    previous = bytes
    self.postMessage({ wasmBytes: bytes })
  }

  // Sample after dispatch, including the final turn of a cell.
  self.addEventListener('message', () => {
    if (pending) return
    pending = true
    setTimeout(sample, 0)
  })
}
