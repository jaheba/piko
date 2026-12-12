import { ClassInstance, ExternalModule } from '@pydantic/monty/wasm'

const maxBytes = 32_000_000

function limitedResponse(response, limit) {
  // Count decoded bytes as they arrive. Compressed or streamed responses can
  // exceed Monty's memory budget before the body reaches the Python heap.
  let size = 0
  const body = response.body?.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      size += chunk.byteLength
      if (size > limit) {
        throw new RangeError(limit === maxBytes ? 'Download exceeds 32 MB' : 'Response exceeds requested range')
      }
      controller.enqueue(chunk)
    },
  }))
  return new Response(body, response)
}

function wrapResponse(response) {
  const { url } = response
  return new ClassInstance(limitedResponse(response, maxBytes), {
    eagerAttrs: ['ok', 'status', 'statusText', 'url'],
    allowedMethods: ['bytes', 'arrayBuffer', 'text', 'json'],
    convertValue(name, value) {
      // Reconstructing the response drops its final URL. Monty also expects
      // binary values as typed arrays, which become Python bytes.
      if (name === 'url') return url
      return name === 'arrayBuffer' ? new Uint8Array(value) : value
    },
  })
}

export function browserModule(allowFetch) {
  function request(input, options) {
    if (typeof input !== 'string') throw new TypeError('Expected a URL string')
    const url = new URL(input, globalThis.location?.href)
    if (url.protocol !== 'https:' && url.protocol !== 'http:') {
      throw new TypeError('Expected an HTTP or HTTPS URL')
    }
    if (!allowFetch(url.origin)) throw new Error('Download cancelled')

    return globalThis.fetch(url, {
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
      signal: AbortSignal.timeout(30_000),
      ...options,
    })
  }

  return new ExternalModule({
    async fetch(input, ...options) {
      if (options.length) throw new TypeError('Expected fetch(url)')
      return wrapResponse(await request(input))
    },

    async file_size(url) {
      const response = await request(url, { method: 'HEAD' })
      if (!response.ok) throw new Error(`HEAD failed with HTTP ${response.status}`)
      const length = response.headers.get('Content-Length')
      if (!/^\d+$/.test(length) || !Number.isSafeInteger(Number(length))) {
        throw new Error('Remote file requires a Content-Length header')
      }
      return Number(length)
    },

    async read_range(url, start, size, total) {
      if (![start, size, total].every(Number.isSafeInteger) || start < 0 || size <= 0 || start + size > total) {
        throw new RangeError('Invalid remote byte range')
      }
      if (size > maxBytes) throw new RangeError('Requested range exceeds 32 MB')

      const range = `${start}-${start + size - 1}`
      const response = await request(url, { headers: { Range: `bytes=${range}` } })
      // CORS can hide Content-Range. Always require 206 and the exact byte
      // count, and verify offsets and file size whenever the header is visible.
      const contentRange = response.headers.get('Content-Range')
      if (response.status !== 206) {
        await response.body?.cancel()
        throw new Error(`Expected HTTP 206 for bytes ${range}, received HTTP ${response.status}`)
      }
      if (contentRange !== null && contentRange !== `bytes ${range}/${total}`) {
        await response.body?.cancel()
        throw new Error(`Unexpected Content-Range: ${contentRange}`)
      }
      const bytes = await limitedResponse(response, size).bytes()
      if (bytes.length !== size) throw new Error('Truncated remote byte range')
      return bytes
    },
  })
}
