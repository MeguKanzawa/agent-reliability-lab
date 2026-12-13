"""Tests for scripts/run_experiment.py, with fake adapters (no API calls)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from arl.data.loader import PROJECT_ROOT
from arl.models.base import InfraError, ModelAdapter, ModelTurn
from arl.storage.repository import ResultsRepository

SCRIPT = PROJECT_ROOT / "scripts" / "run_experiment.py"
SAMPLE = str(PROJECT_ROOT / "configs" / "sample.toml")


def load_script():
    spec = importlib.util.spec_from_file_location("run_experiment", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Answers(ModelAdapter):
    def complete(self, messages, tools):
        return ModelTurn("ANSWER: 0", [], 10, 2, 0.0)


class Down(ModelAdapter):
    def complete(self, messages, tools):
        raise InfraError("Connection refused")


@pytest.fixture
def script(monkeypatch):
    module = load_script()
    monkeypatch.setattr(module, "build_adapter", lambda name, settings: Answers(name, "id"))
    monkeypatch.setattr(module, "load_dotenv", lambda: None)
    return module


def test_dry_run_prints_the_plan_and_calls_nothing(script, tmp_path, capsys):
    assert script.main([SAMPLE, "--dry-run", "--output-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "30 trials" in out
    assert "qwen3.5-4b" in out and "llama3.2-3b" in out
    assert list(tmp_path.iterdir()) == []


def test_model_flag_runs_one_model_into_its_own_file(script, tmp_path, capsys):
    assert script.main([SAMPLE, "--model", "qwen3.5-4b", "--output-dir", str(tmp_path)]) == 0
    repo = ResultsRepository(tmp_path)
    assert [p.name for p in repo.trace_files()] == ["qwen3.5-4b.jsonl"]
    assert len(repo.load_traces()) == 15
    assert "15 trials run" in capsys.readouterr().out


def test_limit_then_resume(script, tmp_path):
    args = [SAMPLE, "--model", "llama3.2-3b", "--output-dir", str(tmp_path)]
    script.main([*args, "--limit", "4"])
    assert len(ResultsRepository(tmp_path).load_traces()) == 4
    script.main(args)
    assert len(ResultsRepository(tmp_path).load_traces()) == 15


def test_a_server_outage_stops_the_run_with_exit_code_1(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "build_adapter", lambda name, settings: Down(name, "id"))
    config = tmp_path / "run.toml"
    config.write_text("infra_retries = 0\n" + Path(SAMPLE).read_text())
    out_dir = tmp_path / "out"
    assert script.main([str(config), "--model", "qwen3.5-4b", "--output-dir", str(out_dir)]) == 1
    assert "Stopped early" in capsys.readouterr().out
    assert len(ResultsRepository(out_dir).load_traces()) == 3


def test_a_model_whose_adapter_is_not_written_is_explained(script, monkeypatch, tmp_path, capsys):
    def build(name, settings):
        if name == "llama3.2-3b":
            raise RuntimeError("arl.models.llama_adapter does not exist yet (Person A writes it)")
        return Answers(name, "id")

    monkeypatch.setattr(script, "build_adapter", build)
    assert script.main([SAMPLE, "--output-dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "Cannot run llama3.2-3b: arl.models.llama_adapter does not exist yet" in out
    assert "add: --model qwen3.5-4b" in out
    assert not ResultsRepository(tmp_path).trace_files()  # nothing ran
    assert script.main([SAMPLE, "--model", "llama3.2-3b", "--output-dir", str(tmp_path)]) == 1
    assert "add:" not in capsys.readouterr().out  # no other model to suggest


def test_missing_tasks_file_is_explained(script, tmp_path, capsys):
    config = tmp_path / "run.toml"
    config.write_text(
        Path(SAMPLE).read_text().replace("tests/fixtures/tasks_sample.jsonl", "data/nope.jsonl")
    )
    assert script.main([str(config), "--dry-run"]) == 1
    assert "build_tasks.py" in capsys.readouterr().out
