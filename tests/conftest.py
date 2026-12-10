from importlib import import_module

import pytest


@pytest.fixture
def piko():
    return import_module("piko")
