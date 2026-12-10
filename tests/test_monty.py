from pathlib import Path

import pytest

from tests import test_aggregations, test_batch_operations, test_record_joins

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def monty():
    runtime = pytest.importorskip("pydantic_monty")
    with (
        runtime.MountDir(
            host_path=ROOT / "src", virtual_path="/data", mode="read-only"
        ) as source,
        runtime.MountDir(
            host_path=ROOT / "tests",
            virtual_path="/data/tests",
            mode="read-only",
        ) as tests,
        runtime.MountDir(
            host_path=ROOT / "examples",
            virtual_path="/data/examples",
            mode="read-only",
        ) as examples,
        runtime.Monty() as pool,
    ):
        yield pool, [source, tests, examples]


@pytest.mark.parametrize(
    ("module", "name"),
    [
        pytest.param(module.__name__, name, id=name)
        for module in (
            test_aggregations,
            test_batch_operations,
            test_record_joins,
        )
        for name, check in vars(module).items()
        if name.startswith("test_") and callable(check)
    ],
)
def test_piko_in_monty(monty, module, name):
    pool, mounts = monty
    with pool.checkout() as session:
        # Monty imports the same test function that pytest collects on CPython.
        session.feed_run(
            f"import piko as pk\nfrom {module} import {name}\n{name}(pk)",
            mount=mounts,
        )
