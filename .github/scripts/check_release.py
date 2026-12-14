"""Verify a coordinated Piko release from the built distributions."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

DIST = Path(sys.argv[1]).resolve()
VERSION = tomllib.loads(Path("piko/pyproject.toml").read_text())["project"][
    "version"
]
PACKAGES = ("piko-piko", "piko-np", "piko-parquet", "piko-science")


def release_notes():
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", VERSION):
        raise SystemExit(f"Expected a stable version, got {VERSION}")
    if os.getenv("GITHUB_EVENT_NAME") == "release":
        tag = os.environ["GITHUB_REF_NAME"]
        if tag != VERSION:
            raise SystemExit(f"Tag {tag} does not match version {VERSION}")

    changelog = Path("CHANGELOG.md").read_text()
    _, heading, rest = changelog.partition(f"\n## {VERSION}\n")
    notes = rest.partition("\n## ")[0].strip()
    if not heading or not notes:
        raise SystemExit(f"Missing changelog entry for {VERSION}")
    return notes


def check_files():
    expected = {
        f"{package.replace('-', '_')}-{VERSION}{suffix}"
        for package in PACKAGES
        for suffix in ("-py3-none-any.whl", ".tar.gz")
    }
    files = {path.name for path in DIST.glob("*.whl")}
    files.update(path.name for path in DIST.glob("*.tar.gz"))
    if files != expected:
        raise SystemExit(f"Missing or unexpected files: {files ^ expected}")


def check_install(*packages):
    # Each extension must pull in core on its own. Isolated mode keeps the
    # checkout and the developer's editable installs out of the import path.
    with TemporaryDirectory() as tmp:
        env = Path(tmp) / "env"
        python = env / "bin/python"
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, env], check=True
        )
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "--no-index",
                # Local rebuilds can reuse a version and filename.
                "--no-cache",
                "--find-links",
                DIST,
                "--only-binary",
                ":all:",
                *packages,
            ],
            check=True,
        )
        subprocess.run(
            [python, "-I", "-c", SMOKE_TEST, VERSION, *packages],
            cwd=tmp,
            check=True,
        )


SMOKE_TEST = """
import sys
from importlib.metadata import version
from importlib.util import find_spec

import piko as pk

expected, *packages = sys.argv[1:]
assert version("piko-piko") == expected
frame = pk.DataFrame({"n": [2, 3]})
assert frame.rows() == [(2,), (3,)]
if "piko-science" in packages:
    import piko.science as science
    from piko.science import signal
    assert "stats" in dir(science)
    assert "piko.science.stats" not in sys.modules
    for name in science.__all__:
        module = getattr(science, name)
        for key in module.__all__:
            getattr(module, key)
    from piko.science import linalg, ndimage, sparse, stats
    x, info = sparse.linalg.cg(sparse.eye_array(2), [2., 3.])
    assert info == 0 and x.tolist() == [2., 3.]
    assert ndimage.label([[1, 0], [0, 1]])[1] == 2
    assert find_spec("scipy") is None
    assert find_spec("numpy") is None
    assert linalg.solve([[2, 0], [0, 3]], [4, 9]).tolist() == [2.0, 3.0]
    assert stats.rankdata(frame["n"]).tolist() == [1, 2]
    assert signal.find_peaks([0, 1, 0])[0].tolist() == [1]
    packages.append("piko-np")
for module in ("np", "parquet", "science"):
    present = f"piko-{module}" in packages
    assert (find_spec(f"piko.{module}") is not None) == present
    if present:
        assert version(f"piko-{module}") == expected
if "piko-np" in packages:
    from piko import np
    assert np.square(frame.to_numpy()).tolist() == [[4], [9]]
if "piko-parquet" in packages:
    import piko.parquet as pq
    assert pq.read_parquet(frame.write_parquet(compression="zstd")).equals(frame)
"""

if __name__ == "__main__":
    notes = release_notes()
    check_files()
    for package in PACKAGES:
        check_install(package)
    check_install("piko-np", "piko-parquet", "piko-science")
    (DIST / "notes.md").write_text(notes + "\n")
