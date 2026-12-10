from importlib import import_module
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def piko():
    return import_module("piko")


@pytest.fixture(scope="module")
def monty_runner():
    monty = pytest.importorskip("pydantic_monty")
    with (
        monty.MountDir(
            host_path=ROOT / "src", virtual_path="/data", mode="read-only"
        ) as mount,
        monty.Monty() as pool,
    ):

        def run(source):
            with pool.checkout() as session:
                return session.feed_run(
                    source + "\nresult",
                    mount=mount,
                    print_callback=lambda *_: None,
                )

        yield run


@pytest.fixture(params=["cpython", "monty"])
def run_piko(request):
    def run_cpython(source):
        namespace = {"__name__": "__test__"}
        exec(source, namespace)  # noqa: S102 (shared test fixtures)
        return namespace["result"]

    run = (
        run_cpython
        if request.param == "cpython"
        else request.getfixturevalue("monty_runner")
    )
    return lambda source: run("import piko as pk\n" + source)
