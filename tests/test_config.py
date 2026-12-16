"""Tests for arl.experiments.config: run configs, the model catalog and build_adapter."""

from __future__ import annotations

import sys
import types

import pytest

from arl.data.loader import PROJECT_ROOT
from arl.experiments import config as config_module
from arl.experiments.config import (
    ModelSettings,
    RunConfig,
    build_adapter,
    load_config,
    load_models,
)
from arl.storage.schema import Condition

CONFIGS = PROJECT_ROOT / "configs"
VALID = """
name = "t"
seed = 1
tasks_file = "data/tasks.jsonl"
n_tasks = 2
models = ["a"]
conditions = ["baseline"]
output_dir = "results/scratch/t"
"""


def write(tmp_path, text: str):
    path = tmp_path / "run.toml"
    path.write_text(text)
    return path


# --- the real config files ----------------------------------------------------------------


OPEN_MODELS = ["qwen3.5-4b", "llama3.2-3b"]


@pytest.mark.parametrize(
    ("name", "n_tasks", "repeats", "models"),
    [
        ("pilot", 20, 3, OPEN_MODELS),
        ("full", 100, 1, [*OPEN_MODELS, "fable-5.2"]),  # the reference model: final run only
        ("sample", 5, 1, OPEN_MODELS),
    ],
)
def test_project_configs_load(name, n_tasks, repeats, models):
    config = load_config(CONFIGS / f"{name}.toml")
    assert (config.name, config.n_tasks, config.repeats) == (name, n_tasks, repeats)
    assert config.models == models
    assert config.conditions == [Condition.BASELINE, Condition.STRESS, Condition.RECOVERY]
    assert config.tasks_file.is_absolute()


def test_project_configs_only_name_catalog_models():
    catalog = load_models()
    for name in ("pilot", "full", "sample", "full-qwen-0.8b", "stale-schema"):
        assert set(load_config(CONFIGS / f"{name}.toml").models) <= set(catalog)


def test_sample_config_replays_recorded_tools():
    config = load_config(CONFIGS / "sample.toml")
    assert config.recorded_tools is not None and config.recorded_tools.exists()
    assert config.tasks_file.exists()


# --- RunConfig validation -----------------------------------------------------------------


def test_defaults_and_root_relative_paths(tmp_path):
    config = load_config(write(tmp_path, VALID))
    assert config.tasks_file == PROJECT_ROOT / "data" / "tasks.jsonl"
    assert (config.repeats, config.max_steps, config.infra_retries) == (1, 6, 2)
    assert config.stress_mode == "stale_docs"
    assert config.recorded_tools is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ('models = ["a", "a"]', "twice"),
        ('name = "my run"', "name"),
        ("surprise = 1", "surprise"),
    ],
)
def test_bad_configs_name_the_problem(tmp_path, change, message):
    key = change.split(" =")[0]
    lines = [line for line in VALID.splitlines() if not line.startswith(f"{key} =")]
    path = write(tmp_path, "\n".join([*lines, change]))
    with pytest.raises(ValueError, match=message):
        load_config(path)


# --- model catalog ------------------------------------------------------------------------


def test_model_catalog_loads():
    catalog = load_models()
    qwen, llama = catalog["qwen3.5-4b"], catalog["llama3.2-3b"]
    assert (qwen.adapter, qwen.usd_per_mtok, qwen.options) == (
        "qwen",
        None,
        {"enable_thinking": False},
    )
    assert (llama.adapter, llama.usd_per_mtok, llama.options) == ("llama", None, {})
    fable = catalog["fable-5.2"]
    assert (fable.adapter, fable.model_id, fable.api_key_env, fable.base_url_env) == (
        "anthropic",
        "claude-fable-5-2",
        "ANTHROPIC_API_KEY",
        None,
    )
    assert (fable.usd_per_mtok, fable.options) == (
        (8.0, 40.0),
        {"effort": "low", "max_tokens": 16000},
    )


def test_bad_catalog_entry_is_an_error(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text('[m]\nadapter = "claude"\nmodel_id = "x"\n')
    with pytest.raises(ValueError, match="adapter"):
        load_models(path)


# --- build_adapter ------------------------------------------------------------------------


class RecordingAdapter:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.fixture
def fake_module(monkeypatch):
    module = types.SimpleNamespace(RecordingAdapter=RecordingAdapter)
    monkeypatch.setitem(sys.modules, "fake_adapter_module", module)
    monkeypatch.setitem(config_module.ADAPTERS, "qwen", ("fake_adapter_module", "RecordingAdapter"))


def test_build_adapter_passes_settings_and_environment(fake_module):
    settings = ModelSettings(
        adapter="qwen",
        model_id="Qwen/Qwen3.5-4B",
        base_url_env="QWEN_BASE_URL",
        api_key_env="QWEN_API_KEY",
        options={"enable_thinking": False},
    )
    env = {"QWEN_BASE_URL": "http://gpu:8000/v1", "QWEN_API_KEY": "EMPTY"}
    adapter = build_adapter("qwen3.5-4b", settings, env)
    assert adapter.kwargs == {
        "name": "qwen3.5-4b",
        "model_id": "Qwen/Qwen3.5-4B",
        "usd_per_mtok": None,
        "base_url": "http://gpu:8000/v1",
        "api_key": "EMPTY",
        "timeout_s": 60,
        "enable_thinking": False,
    }


def test_build_adapter_explains_a_missing_adapter_module(monkeypatch):
    monkeypatch.setitem(config_module.ADAPTERS, "llama", ("arl.models.nope", "X"))
    with pytest.raises(RuntimeError, match="arl.models.nope does not exist"):
        build_adapter("llama", ModelSettings(adapter="llama", model_id="m"), env={})


def test_build_adapter_reraises_a_missing_dependency(monkeypatch):
    def broken_import(name):
        raise ModuleNotFoundError("No module named 'vllm_client'", name="vllm_client")

    monkeypatch.setattr(config_module.importlib, "import_module", broken_import)
    with pytest.raises(ModuleNotFoundError, match="vllm_client"):
        build_adapter("q", ModelSettings(adapter="qwen", model_id="m"), env={})


def test_portable_dump_writes_project_paths_relative_to_the_root(tmp_path):
    config = load_config(CONFIGS / "sample.toml").model_copy(update={"output_dir": tmp_path})
    data = config.portable_dump()
    assert data["tasks_file"] == "tests/fixtures/tasks_sample.jsonl"
    assert data["recorded_tools"] == "tests/fixtures/tool_results_sample.json"
    assert data["data_file"] == "data/raw/Online Retail.xlsx"
    assert data["output_dir"] == str(tmp_path)  # outside the project: kept absolute
    assert RunConfig.model_validate(data) == config


def test_qwen_small_config_is_the_full_run_for_one_model():
    # Only the model list and the output folder differ, so the trial ids match the saved traces.
    full = load_config(CONFIGS / "full.toml")
    small = load_config(CONFIGS / "full-qwen-0.8b.toml")
    same = ["name", "seed", "tasks_file", "n_tasks", "repeats", "conditions", "max_steps"]
    assert [getattr(small, key) for key in same] == [getattr(full, key) for key in same]
    assert small.models == ["qwen3.5-0.8b"]
    assert small.output_dir != full.output_dir


def test_stale_schema_config_is_the_full_run_with_the_harder_stress():
    # The same tasks, seed and steps as the full run, for all four models; only the stress mode,
    # the run name (so trial ids differ) and the output folder change.
    full = load_config(CONFIGS / "full.toml")
    stale = load_config(CONFIGS / "stale-schema.toml")
    same = ["seed", "tasks_file", "n_tasks", "repeats", "conditions", "max_steps"]
    assert [getattr(stale, key) for key in same] == [getattr(full, key) for key in same]
    assert (full.stress_mode, stale.stress_mode) == ("stale_docs", "stale_schema")
    assert stale.models == [*full.models, "qwen3.5-0.8b"]
    assert stale.name != full.name
    assert stale.output_dir != full.output_dir
