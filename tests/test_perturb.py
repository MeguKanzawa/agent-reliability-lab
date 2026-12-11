"""Tests for arl.experiments.perturb: each condition changes only what it should."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from arl.agents.prompts import build_system_prompt
from arl.experiments.perturb import PerturbationEngine, TrialSetup
from arl.storage.schema import Condition

ENGINE = PerturbationEngine()


def changed_fields(a: TrialSetup, b: TrialSetup) -> set[str]:
    left, right = asdict(a), asdict(b)
    return {key for key in left if left[key] != right[key]}


def test_baseline_shows_and_enforces_v1_without_retry():
    setup = ENGINE.apply(Condition.BASELINE)
    assert (setup.shown_version, setup.enforced_version, setup.retry_budget) == ("v1", "v1", 0)


def test_stress_shows_and_enforces_v2_without_retry():
    setup = ENGINE.apply(Condition.STRESS)
    assert (setup.shown_version, setup.enforced_version, setup.retry_budget) == ("v2", "v2", 0)


def test_recovery_is_stress_plus_one_retry():
    setup = ENGINE.apply(Condition.RECOVERY)
    assert (setup.shown_version, setup.enforced_version, setup.retry_budget) == ("v2", "v2", 1)


def test_baseline_and_stress_differ_only_in_the_interface_version():
    diff = changed_fields(ENGINE.apply("baseline"), ENGINE.apply("stress"))
    assert diff == {"condition", "shown_version", "enforced_version"}


def test_stress_and_recovery_differ_only_in_the_retry_budget():
    diff = changed_fields(ENGINE.apply("stress"), ENGINE.apply("recovery"))
    assert diff == {"condition", "retry_budget"}


def test_every_condition_gets_the_same_system_prompt():
    prompts = {ENGINE.apply(c).system_prompt for c in Condition}
    assert prompts == {build_system_prompt()}


def test_stale_schema_mode_shows_v1_but_enforces_v2():
    engine = PerturbationEngine(mode="stale_schema")
    stress = engine.apply("stress")
    assert (stress.shown_version, stress.enforced_version) == ("v1", "v2")
    assert engine.apply("baseline").enforced_version == "v1"


def test_recovery_retries_can_be_raised_for_ablations():
    assert PerturbationEngine(recovery_retries=2).apply("recovery").retry_budget == 2


def test_accepts_strings_and_rejects_unknown_conditions():
    assert ENGINE.apply("recovery").condition is Condition.RECOVERY
    with pytest.raises(ValueError):
        ENGINE.apply("chaos")


@pytest.mark.parametrize(
    "kwargs", [{"mode": "random"}, {"recovery_retries": -1}], ids=["mode", "retries"]
)
def test_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        PerturbationEngine(**kwargs)
