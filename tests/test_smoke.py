"""Placeholder test so CI is green from the first commit. Replace as real modules land."""

import importlib

import pytest

import arl

SUBPACKAGES = ["data", "models", "agents", "experiments", "evaluation", "storage", "dashboard"]


def test_version_is_set():
    assert arl.__version__.count(".") == 2


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name):
    assert importlib.import_module(f"arl.{name}") is not None
