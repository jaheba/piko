# Agent instructions

Piko is a pure-Python, eager dataframe library for small tables on CPython and
Monty. It has no runtime dependencies.

## Code and Git

- Never include "codex" in Git branch names. Use short, descriptive names without an agent prefix.
- Use blank lines to separate logical steps and make code easy to scan.
- Add concise comments explaining non-obvious behavior, supported operand types, and why a fallback or special case is needed. Avoid comments that merely repeat the code.
- Keep changes focused and follow the surrounding code. Put helpers in the module that owns the behavior.
- Export public names from `piko` and use a leading underscore for internal modules.
- Format changed Python files with `uv run --locked ruff format`.

## Tests and compatibility

- Preserve the same public behavior on CPython and Monty. Add regression cases to the existing feature-level tests and use the `run_piko` fixture for cases that should run on both interpreters.
- Add comparisons under `tests/compat/` for behavior intended to match Polars. For copied upstream cases, pin the source and preserve the original assertions.
- Run `uv run --locked pytest` to match CI. For affected shared tests, also run `uv run --with pydantic-monty pytest` with the relevant test paths.

## Documentation

- Update [the API reference](docs/api.md) when public behavior changes. Document intentional Polars differences alongside the affected API and update any affected usage examples or README claims.
