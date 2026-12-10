"""Launch the Piko example notebook with Monty WebAssembly in a browser."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    npm = shutil.which("npm")
    if npm is None:
        raise SystemExit("The notebook needs Node.js 22.18 or later and npm.")

    notebook = Path(__file__).resolve().parent
    lock_hash = hashlib.sha256(
        (notebook / "package-lock.json").read_bytes()
    ).digest()
    dependencies = notebook / "node_modules"
    stamp = dependencies / ".piko-notebook-lock"
    if not stamp.is_file() or stamp.read_bytes() != lock_hash:
        subprocess.run([npm, "ci"], cwd=notebook, check=True)
        stamp.write_bytes(lock_hash)

    os.chdir(notebook)
    os.execv(npm, [npm, "run", "dev", "--", "--host", "127.0.0.1", "--open"])


if __name__ == "__main__":
    main()
