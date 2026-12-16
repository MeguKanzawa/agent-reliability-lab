"""The package imports and carries a version: the cheapest check that the install works."""

import importlib

import arl

SUBPACKAGES = ["data", "models", "agents", "experiments", "evaluation", "storage", "dashboard"]


def test_package_has_a_version_and_every_subpackage_imports():
    assert arl.__version__.count(".") == 2
    for name in SUBPACKAGES:
        assert importlib.import_module(f"arl.{name}") is not None, name
