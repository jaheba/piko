import { defineConfig, searchForWorkspaceRoot } from 'vite'
import { fileURLToPath } from 'node:url'

export default defineConfig({
  base: './',
  // Preserve Monty's worker entry and WASM asset URLs for Vite to bundle.
  optimizeDeps: { exclude: ['@pydantic/monty/wasm', '@pydantic/monty/wasm/worker'] },
  worker: { format: 'es' },
  build: { target: 'es2022' },
  server: {
    fs: {
      allow: [
        searchForWorkspaceRoot(process.cwd()),
        fileURLToPath(new URL('../../docs/assets/', import.meta.url)),
        fileURLToPath(new URL('../../piko/src/piko/', import.meta.url)),
        fileURLToPath(new URL('../../piko-parquet/src/piko/parquet/', import.meta.url)),
        fileURLToPath(new URL('../data/', import.meta.url)),
      ],
    },
  },
})
