import { defineConfig, searchForWorkspaceRoot } from 'vite'
import { fileURLToPath } from 'node:url'

export default defineConfig({
  base: './',
  // Preserve Monty's worker entry and WASM asset URLs for Vite to bundle.
  optimizeDeps: { exclude: ['@pydantic/monty/wasm'] },
  worker: { format: 'es' },
  build: { target: 'es2022' },
  server: {
    fs: {
      allow: [
        searchForWorkspaceRoot(process.cwd()),
        fileURLToPath(new URL('../../src/piko/', import.meta.url)),
        fileURLToPath(new URL('../data/dow_jones_2011.csv', import.meta.url)),
        fileURLToPath(new URL('../data/iris.csv', import.meta.url)),
      ],
    },
  },
})
