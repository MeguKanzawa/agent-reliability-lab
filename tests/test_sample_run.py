"""Checks tests/fixtures/sample_run/, the 30 scripted trials Person A's scorer is built on."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from arl.data.loader import PROJECT_ROOT
from arl.evaluation.labels import FailureLabel
from arl.storage.repository import ResultsRepository
from arl.storage.schema import Condition, StopReason

SAMPLE_DIR = PROJECT_ROOT / "tests" / "fixtures" / "sample_run"
REPO = ResultsRepository(SAMPLE_DIR)
FRAME = REPO.to_frame()


def test_one_trial_per_model_task_and_condition():
    assert len(FRAME) == 30
    assert not FRAME.duplicated(["model", "task_id", "condition"]).any()
    assert set(FRAME["model"]) == {"qwen3.5-4b", "gpt-6-luna"}
    assert set(FRAME["condition"]) == {c.value for c in Condition}
    assert FRAME["template"].nunique() == 5


def test_every_failure_label_and_stop_reason_appears():
    assert set(FRAME["failure_label"].dropna()) == {label.value for label in FailureLabel}
    assert set(FRAME["stop_reason"]) == {reason.value for reason in StopReason}


def test_scores_agree_with_how_each_trial_stopped():
    successes = 0
    for row in FRAME.itertuples():
        if row.failure_label == "INFRA":
            assert row.stop_reason == "infra_error" and row.attempt == 3
            assert pd.isna(row.success)  # INFRA trials are excluded, not failed
        if row.failure_label == "INVALID_ARGS":
            assert row.stop_reason == "invalid_call"
        if not pd.isna(row.success) and row.success:  # numpy bools: compare by value
            assert row.stop_reason == "answered"
            successes += 1
    assert successes == 16


def test_some_trials_recover_after_one_retry():
    recovered = FRAME[(FRAME["retries_used"] == 1) & FRAME["success"].fillna(False)]
    assert set(recovered["model"]) == {"qwen3.5-4b", "gpt-6-luna"}
    assert set(recovered["condition"]) == {"recovery"}


def test_only_the_hosted_model_has_a_dollar_cost():
    cost = FRAME.groupby("model")["cost_usd"]
    assert cost.apply(lambda s: s.isna().all())["qwen3.5-4b"]
    assert (FRAME.loc[FRAME["model"] == "gpt-6-luna", "cost_usd"].dropna() > 0).all()


def test_scenarios_file_describes_every_trial():
    with (SAMPLE_DIR / "scenarios.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert sorted(row["trial_id"] for row in rows) == sorted(FRAME["trial_id"])
    assert all(row["what"] for row in rows)


@pytest.fixture(scope="module")
def generator():
    path = PROJECT_ROOT / "scripts" / "make_sample_traces.py"
    spec = importlib.util.spec_from_file_location("make_sample_traces", path)
    module = importlib.util.module_from_spec(spec)
    # Python 3.12's @dataclass looks the module up in sys.modules, so register it first.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


def test_fixture_matches_what_the_generator_writes(generator, tmp_path):
    generator.build(tmp_path)
    for path in sorted(SAMPLE_DIR.iterdir()):
        assert path.read_text() == (tmp_path / path.name).read_text(), (
            f"{path.name} is out of date: run uv run python scripts/make_sample_traces.py"
        )
    assert {p.name for p in tmp_path.iterdir()} == {p.name for p in SAMPLE_DIR.iterdir()}


def test_generator_main_rewrites_the_folder(generator, tmp_path, monkeypatch):
    target = tmp_path / "sample_run"
    target.mkdir()
    (target / "stale.jsonl").write_text("old")
    monkeypatch.setattr(generator, "SAMPLE_DIR", target)
    monkeypatch.setattr(generator, "PROJECT_ROOT", tmp_path)
    assert generator.main() == 0
    assert not (target / "stale.jsonl").exists()
    assert len(ResultsRepository(target).load_traces()) == 30


def test_sample_dir_is_a_plain_run_folder():
    assert [p.name for p in REPO.trace_files()] == ["gpt-6-luna.jsonl", "qwen3.5-4b.jsonl"]
    assert Path(REPO.scores_path).exists()
