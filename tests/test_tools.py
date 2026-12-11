"""Tests for arl.agents.tools and arl.agents.prompts: the two interface versions and the docs."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from arl.agents.prompts import ANSWER_PREFIX, DOC_EXAMPLES, build_system_prompt
from arl.agents.tools import (
    RENAMES,
    TOOL_NAMES,
    V1,
    V2,
    args_model,
    to_canonical,
    tool_specs,
)


def rename_keys(schema: dict, renames: dict[str, str]) -> dict:
    """`schema` with the renamed property names, for comparing v1 against v2."""
    out = json.loads(json.dumps(schema))
    out["properties"] = {renames.get(k, k): v for k, v in out["properties"].items()}
    out["required"] = [renames.get(k, k) for k in out["required"]]
    return out


# --- the two versions mean the same thing -------------------------------------------------


def test_every_tool_renames_exactly_one_parameter():
    assert set(RENAMES) == set(V1) == set(V2)
    for tool, renames in RENAMES.items():
        assert len(renames) == 1, tool
        [(old, new)] = renames.items()
        assert old in V1[tool].model_fields
        assert new not in V1[tool].model_fields
        assert new in V2[tool].model_fields


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_v2_schema_is_v1_schema_with_only_the_name_changed(tool):
    v1 = {spec.name: spec for spec in tool_specs("v1")}[tool]
    v2 = {spec.name: spec for spec in tool_specs("v2")}[tool]
    assert v2.description == v1.description
    assert v2.parameters == rename_keys(v1.parameters, RENAMES[tool])
    assert v2.parameters != v1.parameters


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_tool_specs_are_strict_mode_ready(version):
    specs = tool_specs(version)
    assert [s.name for s in specs] == list(TOOL_NAMES)
    for spec in specs:
        params = spec.parameters
        assert spec.description
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert sorted(params["required"]) == sorted(params["properties"])
        assert "title" not in params
        assert all("title" not in p and p["description"] for p in params["properties"].values())


def test_tool_specs_are_cached():
    assert tool_specs("v2") is tool_specs("v2")


# --- validation ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "version", "args"),
    [
        ("get_invoice", "v1", {"invoice_no": "536365"}),
        ("get_invoice", "v2", {"invoice_number": "536365"}),
        ("get_product_sales", "v2", {"product_code": "85123A", "month": "2011-05"}),
        ("get_customer_orders", "v2", {"customer_number": "17850"}),
        ("get_top_products", "v1", {"month": "2011-12", "k": 10}),
        ("get_top_products", "v2", {"month": "2010-12", "limit": 1}),
    ],
)
def test_valid_arguments_pass(tool, version, args):
    assert args_model(tool, version).model_validate(args).model_dump() == args


@pytest.mark.parametrize(
    ("tool", "version", "args", "error_type"),
    [
        ("get_invoice", "v2", {"invoice_no": "536365"}, "extra_forbidden"),  # stale name
        ("get_top_products", "v2", {"month": "2011-05", "limit": 0}, "greater_than_equal"),
        ("get_top_products", "v2", {"month": "2011-05", "limit": 11}, "less_than_equal"),
        ("get_invoice", "v2", {"invoice_number": 536365}, "string_type"),  # wrong type
        ("get_top_products", "v1", {"month": "2011-05", "k": "3"}, "int_type"),  # no coercion
        ("get_customer_orders", "v2", {"customer_number": "17850", "x": 1}, "extra_forbidden"),
        ("get_product_sales", "v1", {"stock_code": "85123A"}, "missing"),
        ("get_invoice", "v1", {"invoice_no": "C536379"}, "string_pattern_mismatch"),
        ("get_product_sales", "v1", {"stock_code": "85123a", "month": "2011-5"}, "pattern"),
    ],
)
def test_invalid_arguments_fail(tool, version, args, error_type):
    with pytest.raises(ValidationError) as info:
        args_model(tool, version).model_validate(args)
    assert any(error_type in err["type"] for err in info.value.errors())


def test_to_canonical_maps_v2_names_back_to_v1():
    args = {"product_code": "85123A", "month": "2011-05"}
    assert to_canonical("get_product_sales", "v2", args) == {
        "stock_code": "85123A",
        "month": "2011-05",
    }


def test_to_canonical_keeps_v1_arguments():
    args = {"month": "2011-05", "k": 3}
    out = to_canonical("get_top_products", "v1", args)
    assert out == args
    assert out is not args


# --- the docs in the system prompt --------------------------------------------------------


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_doc_examples_are_valid_v1_and_stale_for_v2(tool):
    example = DOC_EXAMPLES[tool]
    args_model(tool, "v1").model_validate(example)
    with pytest.raises(ValidationError):
        args_model(tool, "v2").model_validate(example)


def test_system_prompt_shows_every_example_and_the_answer_format():
    prompt = build_system_prompt()
    for tool, example in DOC_EXAMPLES.items():
        assert f"{tool}({json.dumps(example)})" in prompt
    assert f"{ANSWER_PREFIX} <answer>" in prompt


def test_system_prompt_never_mentions_v2_names():
    prompt = build_system_prompt()
    for renames in RENAMES.values():
        for new in renames.values():
            assert new not in prompt
