from importlib import import_module

import pytest


@pytest.fixture
def piko():
    return import_module("piko")


@pytest.fixture(params=["piko", "polars"])
def pk(request):
    return import_module(request.param)
