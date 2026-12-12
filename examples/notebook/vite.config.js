import { defineConfig, searchForWorkspaceRoot } from 'vite'
import { fileURLToPath } from 'node:url'

// Only the embedded notebook needs fixed entry names. MkDocs supplies its HTML.
const docsBuild = {
  outDir: '../../docs/notebook',
  emptyOutDir: false,
  rolldownOptions: {
    input: 'main.js',
    output: {
      entryFileNames: 'assets/main.js',
      assetFileNames: asset => asset.names.includes('main.css') ? 'assets/main.css' : 'assets/[name]-[hash][extname]',
    },
  },
}

export default defineConfig(({ mode }) => ({
  base: './',
  // Preserve Monty's worker entry and WASM asset URLs for Vite to bundle.
  optimizeDeps: { exclude: ['@pydantic/monty/wasm', '@pydantic/monty/wasm/worker'] },
  worker: { format: 'es' },
  build: { target: 'es2022', ...(mode === 'docs' ? docsBuild : {}) },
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
}))
