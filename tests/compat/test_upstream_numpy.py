"""Isolate upstream pytest configuration and module patching from our suite."""

import subprocess
import sys
from pathlib import Path


def test_upstream_numpy():
    runner = Path(__file__).with_name("upstream") / "run_numpy.py"
    result = subprocess.run(
        [sys.executable, str(runner), "-q", "--tb=short"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
