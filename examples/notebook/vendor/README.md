# Monty Lite

The notebook uses a local npm archive because the lite worker isn't published.
It omits static type checking and exports only `@pydantic/monty/wasm` and `@pydantic/monty/wasm/worker`.
The archive includes Monty's licence bundle and the source patch for [Monty c0204f913](https://github.com/pydantic/monty/tree/c0204f9134d40db27d68cf91c537e2864ede50ec).

To rebuild, extract the archive with `tar -xzf` and apply `package/monty-lite.patch` with `git apply` in a clean checkout of that revision.
Install the `wasm32-wasip1` Rust target, then run `npm ci`, `npm run build:wasm:lite`, `npm run build:ts` and `npm run test:wasm:lite` in `crates/monty-js`.
Replace the extracted `package/dist` with the new `dist` and `package/LICENSE` with `crates/monty-runtime/LICENSE`.
Run `npm pack` in the extracted `package` directory and update the notebook dependency and lockfile together.
