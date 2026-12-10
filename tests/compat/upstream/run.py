import sys
from pathlib import Path

import pytest

import piko

if __name__ == "__main__":
    # Apply the alias before collection, only in the upstream test process.
    sys.modules["polars"] = piko
    cases = Path(__file__).with_name("eager.py")
    raise SystemExit(
        pytest.main(["--doctest-modules", "-rx", str(cases), *sys.argv[1:]])
    )
