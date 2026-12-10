import subprocess
import sys
from pathlib import Path


def test_upstream_polars():
    runner = Path(__file__).with_name("upstream") / "run.py"
    result = subprocess.run(
        [sys.executable, str(runner), "-q"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
