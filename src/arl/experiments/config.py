"""Run configs (configs/*.toml) and the model catalog (configs/models.toml).

Both are validated with Pydantic when loaded, so a typo fails at once with a clear message
instead of halfway through a paid run. Relative paths are relative to the project root.
API keys and server URLs come from the environment (.env), never from these files.
"""

from __future__ import annotations

import importlib
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from arl.data.loader import PROJECT_ROOT, RAW_PATH
from arl.experiments.perturb import StressMode
from arl.models.base import ModelAdapter
from arl.storage.schema import Condition

MODELS_FILE = PROJECT_ROOT / "configs" / "models.toml"
PATH_FIELDS = ("tasks_file", "output_dir", "data_file", "recorded_tools")


class RunConfig(BaseModel):
    """One experiment run, such as configs/pilot.toml or configs/full.toml."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    seed: int
    tasks_file: Path
    n_tasks: int = Field(gt=0)
    repeats: int = Field(default=1, ge=1)  # k, for pass^k
    models: list[str] = Field(min_length=1)
    conditions: list[Condition] = Field(min_length=1)
    max_steps: int = Field(default=6, ge=1, le=20)
    output_dir: Path
    data_file: Path = RAW_PATH  # the raw UCI file; cleaned when the run starts
    recorded_tools: Path | None = None  # replay recorded tool results instead of the data
    stress_mode: StressMode = "stale_docs"
    infra_retries: int = Field(default=2, ge=0, le=5)  # re-runs of a trial that hit INFRA

    @field_validator("models", "conditions")
    @classmethod
    def _no_repeats(cls, values: list) -> list:
        if len(set(values)) != len(values):
            raise ValueError("lists a value twice")
        return values

    @field_validator(*PATH_FIELDS)
    @classmethod
    def _from_project_root(cls, path: Path | None) -> Path | None:
        return path if path is None or path.is_absolute() else PROJECT_ROOT / path

    def portable_dump(self) -> dict[str, Any]:
        """The config as JSON data, with paths inside the project relative to its root, so
        saved run metadata names no local folder and still loads on another clone."""
        data = self.model_dump(mode="json")
        for field in PATH_FIELDS:
            path = getattr(self, field)
            if path is not None and path.is_relative_to(PROJECT_ROOT):
                data[field] = path.relative_to(PROJECT_ROOT).as_posix()
        return data


def load_config(path: str | Path) -> RunConfig:
    """Read and validate a run config. Raises ValueError naming the file and the problem."""
    path = Path(path)
    try:
        return RunConfig.model_validate(tomllib.loads(path.read_text()))
    except (tomllib.TOMLDecodeError, ValidationError) as err:
        raise ValueError(f"{path}: {err}") from err


class ModelSettings(BaseModel):
    """One entry of configs/models.toml."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter: Literal["qwen", "llama", "anthropic"]
    model_id: str
    base_url_env: str | None = None  # environment variable holding the server URL
    api_key_env: str | None = None  # environment variable holding the API key
    timeout_s: float = Field(default=60, gt=0)
    usd_per_mtok: tuple[float, float] | None = None  # (input, output); None if self-hosted
    options: dict[str, Any] = Field(default_factory=dict)  # passed on to the adapter


def load_models(path: str | Path = MODELS_FILE) -> dict[str, ModelSettings]:
    """Read and validate the model catalog."""
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text())
        return {name: ModelSettings.model_validate(entry) for name, entry in raw.items()}
    except (tomllib.TOMLDecodeError, ValidationError) as err:
        raise ValueError(f"{path}: {err}") from err


# adapter kind -> (module, class, owner)
ADAPTERS = {
    "qwen": ("arl.models.qwen_adapter", "QwenAdapter", "Person B"),
    "llama": ("arl.models.llama_adapter", "LlamaAdapter", "Person A"),
    "anthropic": ("arl.models.anthropic_adapter", "AnthropicAdapter", "Person B"),
}


def build_adapter(
    name: str, settings: ModelSettings, env: Mapping[str, str] = os.environ
) -> ModelAdapter:
    """Create the adapter for catalog entry `name`.

    Every adapter class accepts the same keyword arguments: name, model_id, usd_per_mtok,
    base_url, api_key and timeout_s, plus its own `options`. The URL and key are read from
    the environment variables the entry names.
    """
    module_name, class_name, owner = ADAPTERS[settings.adapter]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as err:
        if err.name != module_name:
            raise
        raise RuntimeError(f"{module_name} does not exist yet ({owner} writes it)") from err
    adapter_class = getattr(module, class_name)
    return adapter_class(
        name=name,
        model_id=settings.model_id,
        usd_per_mtok=settings.usd_per_mtok,
        base_url=env.get(settings.base_url_env) if settings.base_url_env else None,
        api_key=env.get(settings.api_key_env) if settings.api_key_env else None,
        timeout_s=settings.timeout_s,
        **settings.options,
    )
