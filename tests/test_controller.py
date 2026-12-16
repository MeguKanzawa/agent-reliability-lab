"""Tests for arl.experiments.controller: planning, resuming, INFRA re-runs and metadata."""

from __future__ import annotations

import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from arl.agents.registry import recorded_handlers
from arl.data.tasks import load_tasks
from arl.experiments import controller as controller_module
from arl.experiments.config import RunConfig
from arl.experiments.controller import ExperimentController, RunSummary, git_version
from arl.models.base import InfraError, ModelAdapter, ModelTurn
from arl.models.fake import FakeAdapter, call, say
from arl.storage.repository import ResultsRepository
from arl.storage.schema import Condition, StopReason

FIXTURES = Path(__file__).parent / "fixtures"
TASKS = load_tasks(FIXTURES / "tasks_sample.jsonl")
HANDLERS = recorded_handlers(FIXTURES / "tool_results_sample.json")
NOW = datetime(2026, 12, 11, 14, 0, tzinfo=UTC)


class AlwaysAnswers(ModelAdapter):
    """Answers every request at once, without calling a tool."""

    def __init__(self, name: str = "m1"):
        super().__init__(name, f"{name}-id")
        self.calls = 0

    def complete(self, messages, tools):
        self.calls += 1
        return ModelTurn("ANSWER: 0", [], 100, 5, 0.1)


class FailsFirst(AlwaysAnswers):
    """Raises InfraError for the first `failures` requests, then answers."""

    def __init__(self, failures: int, name: str = "m1"):
        super().__init__(name)
        self.failures = failures

    def complete(self, messages, tools):
        if self.failures:
            self.failures -= 1
            raise InfraError("503 Service Unavailable")
        return super().complete(messages, tools)


class DiesAfter(AlwaysAnswers):
    """Simulates the process being killed after `n` requests."""

    def __init__(self, n: int, name: str = "m1"):
        super().__init__(name)
        self.n = n

    def complete(self, messages, tools):
        if self.calls == self.n:
            raise KeyboardInterrupt
        return super().complete(messages, tools)


def make_config(tmp_path, **overrides) -> RunConfig:
    fields = {
        "name": "test",
        "seed": 7,
        "tasks_file": FIXTURES / "tasks_sample.jsonl",
        "n_tasks": 5,
        "models": ["m1", "m2"],
        "conditions": ["baseline", "stress", "recovery"],
        "max_steps": 4,
        "output_dir": tmp_path,
    }
    return RunConfig(**{**fields, **overrides})


def make_controller(tmp_path, adapters=None, sleeps=None, **config_overrides):
    config = make_config(tmp_path, **config_overrides)
    adapters = adapters or {"m1": AlwaysAnswers("m1"), "m2": AlwaysAnswers("m2")}
    return ExperimentController(
        config,
        TASKS,
        adapters,
        HANDLERS,
        ResultsRepository(tmp_path),
        code_version="abc1234",
        backoff_s=2.0,
        sleep=(sleeps.append if sleeps is not None else lambda _: None),
        now=lambda: NOW,
    )


# --- planning -----------------------------------------------------------------------------


def test_plan_has_every_combination_once(tmp_path):
    plan = make_controller(tmp_path, repeats=2).plan()
    assert len(plan) == 5 * 2 * 3 * 2
    assert len({spec.trial_id for spec in plan}) == len(plan)
    assert Counter(spec.condition for spec in plan) == {c: 20 for c in Condition}
    assert plan[0].trial_id.startswith("test:")


def test_plan_order_is_shuffled_by_the_seed(tmp_path):
    ids = [s.trial_id for s in make_controller(tmp_path).plan()]
    assert ids == [s.trial_id for s in make_controller(tmp_path).plan()]
    assert ids != [s.trial_id for s in make_controller(tmp_path, seed=8).plan()]
    assert ids != sorted(ids)


def test_plan_for_one_model(tmp_path):
    assert {s.model for s in make_controller(tmp_path).plan(["m2"])} == {"m2"}


def test_plan_rejects_unknown_models(tmp_path):
    with pytest.raises(ValueError, match="not in config"):
        make_controller(tmp_path).plan(["gpt-9"])


def test_running_a_model_needs_its_adapter(tmp_path):
    controller = make_controller(tmp_path, adapters={"m1": AlwaysAnswers()})
    assert len(controller.plan()) == 30  # planning needs no adapter
    with pytest.raises(ValueError, match="No adapter"):
        controller.run()


def test_progress_counts_done_and_left(tmp_path):
    controller = make_controller(tmp_path)
    controller.run(["m1"], limit=4)
    assert controller.progress() == {
        "m1": {"baseline": 5, "stress": 5, "recovery": 5, "done": 4, "left": 11},
        "m2": {"baseline": 5, "stress": 5, "recovery": 5, "done": 0, "left": 15},
    }


def test_too_few_tasks_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="asks for 6 tasks"):
        make_controller(tmp_path, n_tasks=6)


# --- running ------------------------------------------------------------------------------


def test_run_saves_one_trace_per_trial(tmp_path):
    controller = make_controller(tmp_path)
    summary = controller.run()
    assert summary == RunSummary(planned=30, already_done=0, ran=30, infra=0)
    records = controller.repository.load_traces()
    assert sorted(r.trial_id for r in records) == sorted(s.trial_id for s in controller.plan())


def test_records_carry_the_trial_details(tmp_path):
    controller = make_controller(tmp_path)
    controller.run(["m1"])
    records = {(r.task_id, r.condition): r for r in controller.repository.load_traces("m1")}
    baseline = records[("sample-invoice_total", Condition.BASELINE)]
    stress = records[("sample-invoice_total", Condition.STRESS)]
    assert (baseline.interface_version, baseline.shown_version) == ("v1", "v1")
    assert (stress.interface_version, stress.shown_version) == ("v2", "v2")
    assert baseline.template == "invoice_total"
    assert (baseline.seed, baseline.code_version, baseline.attempt) == (7, "abc1234", 1)
    assert baseline.started_at == "2026-12-11T14:00:00+00:00"
    assert baseline.messages[1]["content"] == TASKS[0].prompt


def test_model_flag_runs_one_model_only(tmp_path):
    controller = make_controller(tmp_path)
    assert controller.run(["m1"]).ran == 15
    assert [p.name for p in controller.repository.trace_files()] == ["m1.jsonl"]


def test_resume_after_a_limit_skips_saved_trials(tmp_path):
    controller = make_controller(tmp_path)
    assert controller.run(limit=7).ran == 7
    summary = controller.run()
    assert (summary.already_done, summary.ran) == (7, 23)
    ids = [r.trial_id for r in controller.repository.load_traces()]
    assert len(ids) == len(set(ids)) == 30


def test_a_run_killed_halfway_resumes_without_duplicates_or_gaps(tmp_path):
    dying = make_controller(tmp_path, adapters={"m1": DiesAfter(4), "m2": DiesAfter(4, "m2")})
    with pytest.raises(KeyboardInterrupt):
        dying.run()
    saved = len(dying.repository.load_traces())
    assert 0 < saved < 30

    fresh = make_controller(tmp_path)
    summary = fresh.run()
    assert (summary.already_done, summary.ran) == (saved, 30 - saved)
    ids = [r.trial_id for r in fresh.repository.load_traces()]
    assert sorted(ids) == sorted(s.trial_id for s in fresh.plan())


def test_nothing_left_to_run(tmp_path):
    controller = make_controller(tmp_path)
    controller.run()
    assert controller.run() == RunSummary(planned=30, already_done=30, ran=0, infra=0)


# --- INFRA --------------------------------------------------------------------------------


def test_infra_trials_are_re_run_with_backoff(tmp_path):
    sleeps: list[float] = []
    controller = make_controller(tmp_path, sleeps=sleeps)
    spec = controller.plan(["m1"])[0]
    record = controller.run_trial(spec, adapter=FailsFirst(2))
    assert record.stop_reason is StopReason.ANSWERED
    assert record.attempt == 3
    assert sleeps == [2.0, 4.0]


def test_infra_trials_give_up_after_the_retries(tmp_path):
    controller = make_controller(tmp_path, adapters={"m1": FailsFirst(99), "m2": AlwaysAnswers()})
    summary = controller.run(["m1"], limit=2)
    assert summary.infra == 2
    record = controller.repository.load_traces("m1")[0]
    assert (record.stop_reason, record.attempt) == (StopReason.INFRA_ERROR, 3)
    assert record.infra_error == "503 Service Unavailable"


def test_a_resumed_run_runs_infra_trials_again(tmp_path, caplog):
    down = make_controller(tmp_path, adapters={"m1": FailsFirst(99), "m2": AlwaysAnswers()})
    down.run(["m1"], limit=2)
    assert down.progress(["m1"])["m1"] == {
        "baseline": 5,
        "stress": 5,
        "recovery": 5,
        "done": 0,
        "left": 15,
    }

    summary = make_controller(tmp_path).run(["m1"])
    assert (summary.already_done, summary.ran, summary.infra) == (0, 15, 0)
    records = down.repository.load_traces("m1")
    assert len(records) == 15
    assert {r.stop_reason for r in records} == {StopReason.ANSWERED}
    assert "appears twice" not in caplog.text


def test_the_run_stops_when_trials_keep_failing_on_the_server(tmp_path):
    controller = make_controller(tmp_path, adapters={"m1": FailsFirst(99), "m2": AlwaysAnswers()})
    summary = controller.run(["m1"])
    assert summary == RunSummary(planned=15, already_done=0, ran=3, infra=3, stopped_early=True)
    assert len(controller.repository.load_traces("m1")) == 3


def test_one_infra_trial_between_good_ones_does_not_stop_the_run(tmp_path):
    controller = make_controller(tmp_path, adapters={"m1": FailsFirst(3), "m2": AlwaysAnswers()})
    summary = controller.run(["m1"])
    assert (summary.ran, summary.infra, summary.stopped_early) == (15, 1, False)


def test_no_infra_retries_means_one_attempt(tmp_path):
    controller = make_controller(tmp_path, infra_retries=0)
    record = controller.run_trial(controller.plan(["m1"])[0], adapter=FailsFirst(1))
    assert (record.stop_reason, record.attempt) == (StopReason.INFRA_ERROR, 1)


# --- a full trial with tool calls ---------------------------------------------------------


def test_recovery_trial_end_to_end(tmp_path):
    controller = make_controller(tmp_path)
    spec = next(
        s
        for s in controller.plan(["m1"])
        if s.task.task_id == "sample-invoice_total" and s.condition is Condition.RECOVERY
    )
    bot = FakeAdapter(
        [
            call("get_invoice", invoice_no="559790"),
            call("get_invoice", invoice_number="559790"),
            say("ANSWER: 326.40"),
        ],
        name="m1",
    )
    record = controller.run_trial(spec, adapter=bot)
    assert record.stop_reason is StopReason.ANSWERED
    assert record.retries_used == 1
    assert [c.valid for c in record.tool_calls] == [False, True]
    assert record.final_answer == "ANSWER: 326.40"


# --- metadata -----------------------------------------------------------------------------


def test_each_session_is_recorded_in_the_meta_file(tmp_path):
    controller = make_controller(tmp_path)
    controller.run(["m1"], limit=3)
    controller.run(["m1"])
    meta = controller.repository.read_meta("m1")
    assert meta["model_id"] == "m1-id"
    assert meta["config"]["name"] == "test"
    assert meta["config"]["tasks_file"] == "tests/fixtures/tasks_sample.jsonl"
    assert [s["trials_to_run"] for s in meta["sessions"]] == [3, 12]
    assert meta["sessions"][0]["code_version"] == "abc1234"
    assert set(meta["sessions"][0]["packages"]) == {"pandas", "pydantic", "openai", "anthropic"}


def test_run_summary_reads_well():
    text = str(RunSummary(planned=30, already_done=7, ran=20, infra=1))
    assert text == "20 trials run, 7 already done, 4 left; 1 ended as INFRA"
    stopped = str(RunSummary(planned=30, already_done=0, ran=3, infra=3, stopped_early=True))
    assert stopped.startswith("3 trials run, 0 already done, 30 left; 3 ended as INFRA. Stopped")
    assert "run the same command again" in stopped


# --- git_version --------------------------------------------------------------------------


def test_git_version_marks_dirty_trees(monkeypatch):
    answers = {"rev-parse": "abc1234", "status": " M src/arl/x.py"}
    monkeypatch.setattr(controller_module, "_git", lambda *args: answers[args[0]])
    assert git_version() == "abc1234-dirty"


def test_git_version_clean_tree(monkeypatch):
    answers = {"rev-parse": "abc1234", "status": ""}
    monkeypatch.setattr(controller_module, "_git", lambda *args: answers[args[0]])
    assert git_version() == "abc1234"


def test_git_version_without_git(monkeypatch):
    def no_git(*args):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(controller_module, "_git", no_git)
    assert git_version() == "unknown"


def test_git_version_in_this_repo():
    assert git_version() != ""


# --- handlers_for -------------------------------------------------------------------------


def test_handlers_for_replays_recorded_tools(tmp_path):
    config = make_config(tmp_path, recorded_tools=FIXTURES / "tool_results_sample.json")
    handlers = controller_module.handlers_for(config)
    assert handlers["get_invoice"](invoice_no="559790")["total_revenue"] == 326.4


def test_handlers_for_cleans_the_data_file(tmp_path, monkeypatch):
    from arl.data import queries

    monkeypatch.setattr(queries, "get_invoice", lambda df, invoice_no: {"rows": len(df)})
    config = make_config(tmp_path, data_file=FIXTURES / "retail_sample.csv")
    handlers = controller_module.handlers_for(config)
    assert handlers["get_invoice"](invoice_no="559790") == {"rows": 214}  # the cleaned fixture
