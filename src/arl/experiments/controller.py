"""ExperimentController: schedules trials, runs them and saves one trace per trial.

A run is every combination of task, model, condition and repeat in the config. Each trial
has a stable id ("<run>:<model>:<task_id>:<condition>:r<repeat>"), so a run that stops
halfway resumes by skipping the ids already saved: no trial runs twice, none goes missing.

Trial order is shuffled with the config's seed, so slow drift on a model server during a
long run hits all three conditions alike. A trial that ends on an InfraError is re-run up to
`infra_retries` times; only its last attempt is saved, with its attempt number. A resumed
run also runs again every trial saved as INFRA. When `max_infra_in_a_row` trials in a row end
as INFRA, the model server is probably down, so the run stops instead of using up the plan.

The seed fixes the tasks, their order and the perturbations. Hosted models can still answer
differently at temperature 0, so exact results come from replaying the saved traces.
"""

from __future__ import annotations

import logging
import platform
import random
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version

from arl.agents.registry import Handler, ToolRegistry, query_handlers, recorded_handlers
from arl.agents.runner import AgentRunner
from arl.agents.trace import Trace
from arl.data.loader import PROJECT_ROOT, load_raw
from arl.data.processor import clean
from arl.data.tasks import Task
from arl.experiments.config import RunConfig
from arl.experiments.perturb import PerturbationEngine, TrialSetup
from arl.models.base import ModelAdapter
from arl.storage.repository import ResultsRepository
from arl.storage.schema import Condition, StopReason, TraceRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrialSpec:
    """One planned trial."""

    trial_id: str
    model: str
    task: Task
    condition: Condition
    repeat: int


@dataclass(frozen=True)
class RunSummary:
    """What one ExperimentController.run() call did; scripts/run_experiment.py prints it."""

    planned: int  # trials in the plan for the models asked for
    already_done: int  # skipped because they were saved before with an outcome
    ran: int  # run and saved in this session
    infra: int  # of those, still INFRA after every retry: the next run runs them again
    stopped_early: bool = False  # stopped because too many trials in a row ended as INFRA

    def __str__(self) -> str:
        left = self.planned - self.already_done - self.ran + self.infra
        text = (
            f"{self.ran} trials run, {self.already_done} already done, {left} left; "
            f"{self.infra} ended as INFRA"
        )
        if self.stopped_early:
            text += (
                ". Stopped early: the last trials all failed on the model server. Check that "
                "it is up, then run the same command again."
            )
        return text


def make_trial_id(run: str, model: str, task_id: str, condition: Condition, repeat: int) -> str:
    """A trial's id, such as "full:llama3.2-3b:final-product_units-16:stress:r0"."""
    return f"{run}:{model}:{task_id}:{condition.value}:r{repeat}"


def handlers_for(config: RunConfig) -> dict[str, Handler]:
    """The tool handlers for a run: the recorded results if the config names a file, else
    the arl.data.queries functions on the cleaned data (cleaning the raw file takes ~30 s)."""
    if config.recorded_tools is not None:
        return recorded_handlers(config.recorded_tools)
    df, _ = clean(load_raw(config.data_file))
    return query_handlers(df)


def git_version() -> str:
    """The current commit, with "-dirty" if tracked files have uncommitted changes."""
    try:
        sha = _git("rev-parse", "--short", "HEAD")
        dirty = _git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, cwd=PROJECT_ROOT
    )
    return result.stdout.strip()


class ExperimentController:
    """Runs a config's trials through the AgentRunner and saves them to a ResultsRepository.

    Args:
        config: The run config.
        tasks: The tasks; the first config.n_tasks are used.
        adapters: The model adapter for each model name in the config.
        handlers: The function behind each tool (see arl.agents.registry).
        repository: Where traces are saved.
        engine: Turns a condition into a TrialSetup. Defaults to the config's stress mode.
        code_version: Saved in every trace. Defaults to the current git commit.
        backoff_s: Seconds to wait before re-running an INFRA trial, times the attempt number.
        max_infra_in_a_row: Stop the run after this many trials in a row end as INFRA
            (None: never stop).
    """

    def __init__(
        self,
        config: RunConfig,
        tasks: Sequence[Task],
        adapters: Mapping[str, ModelAdapter],
        handlers: Mapping[str, Handler],
        repository: ResultsRepository,
        engine: PerturbationEngine | None = None,
        code_version: str | None = None,
        backoff_s: float = 2.0,
        max_infra_in_a_row: int | None = 3,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if len(tasks) < config.n_tasks:
            raise ValueError(f"The config asks for {config.n_tasks} tasks; got {len(tasks)}")
        self.config = config
        self.tasks = list(tasks[: config.n_tasks])
        self.adapters = dict(adapters)
        self.handlers = handlers
        self.repository = repository
        self.engine = engine or PerturbationEngine(mode=config.stress_mode)
        self.code_version = code_version or git_version()
        self.backoff_s = backoff_s
        self.max_infra_in_a_row = max_infra_in_a_row
        self.sleep = sleep
        self.now = now

    def plan(self, models: Sequence[str] | None = None) -> list[TrialSpec]:
        """Every trial of the config for `models` (default: all), in seeded random order."""
        models = self._check_models(models)
        specs = [
            TrialSpec(
                make_trial_id(self.config.name, model, task.task_id, condition, repeat),
                model,
                task,
                condition,
                repeat,
            )
            for model in models
            for task in self.tasks
            for condition in self.config.conditions
            for repeat in range(self.config.repeats)
        ]
        random.Random(self.config.seed).shuffle(specs)
        return specs

    def run(self, models: Sequence[str] | None = None, limit: int | None = None) -> RunSummary:
        """Run every planned trial not done yet (at most `limit` of them) and save each one."""
        models = self._check_models(models)
        if missing := [m for m in models if m not in self.adapters]:
            raise ValueError(f"No adapter for models {missing}")
        specs = self.plan(models)
        done = {model: self.repository.completed_ids(model) for model in models}
        todo = [spec for spec in specs if spec.trial_id not in done[spec.model]]
        already_done = len(specs) - len(todo)
        if limit is not None:
            todo = todo[:limit]
        for model in models:
            self._start_session(model, sum(spec.model == model for spec in todo))

        infra = in_a_row = 0
        for number, spec in enumerate(todo, start=1):
            record = self.run_trial(spec)
            self.repository.append(record)
            failed = record.stop_reason is StopReason.INFRA_ERROR
            infra += failed
            in_a_row = in_a_row + 1 if failed else 0
            logger.info(
                "[%d/%d] %s %s %s -> %s (%d calls, %.1f s)",
                number,
                len(todo),
                spec.model,
                spec.task.task_id,
                spec.condition.value,
                record.stop_reason.value,
                record.model_calls,
                record.latency_s,
            )
            if self.max_infra_in_a_row and in_a_row >= self.max_infra_in_a_row:
                logger.error("%d trials in a row ended as INFRA; stopping the run", in_a_row)
                return RunSummary(len(specs), already_done, number, infra, stopped_early=True)
        return RunSummary(len(specs), already_done, len(todo), infra)

    def run_trial(self, spec: TrialSpec, adapter: ModelAdapter | None = None) -> TraceRecord:
        """Run one trial, re-running it after an InfraError, and return its record (unsaved)."""
        adapter = adapter or self.adapters[spec.model]
        setup = self.engine.apply(spec.condition)
        max_attempts = self.config.infra_retries + 1
        for attempt in range(1, max_attempts + 1):
            started_at = self.now()
            registry = ToolRegistry(
                self.handlers, shown=setup.shown_version, enforced=setup.enforced_version
            )
            runner = AgentRunner(adapter, registry, max_steps=self.config.max_steps)
            trace = runner.run(
                spec.task.prompt,
                system_prompt=setup.system_prompt,
                retry_budget=setup.retry_budget,
            )
            if trace.stop_reason is not StopReason.INFRA_ERROR or attempt == max_attempts:
                break
            logger.warning(
                "%s: infra error, attempt %d of %d", spec.trial_id, attempt, max_attempts
            )
            self.sleep(self.backoff_s * attempt)
        return self._record(spec, setup, trace, attempt, started_at)

    def _record(
        self, spec: TrialSpec, setup: TrialSetup, trace: Trace, attempt: int, started: datetime
    ) -> TraceRecord:
        return TraceRecord(
            trial_id=spec.trial_id,
            run_name=self.config.name,
            model=spec.model,
            condition=spec.condition,
            task_id=spec.task.task_id,
            template=spec.task.template,
            repeat=spec.repeat,
            interface_version=setup.enforced_version,
            shown_version=setup.shown_version,
            messages=trace.messages,
            tool_calls=trace.tool_calls,
            retries_used=trace.retries_used,
            final_answer=trace.final_answer,
            stop_reason=trace.stop_reason,
            infra_error=trace.infra_error,
            model_calls=trace.model_calls,
            input_tokens=trace.input_tokens,
            output_tokens=trace.output_tokens,
            latency_s=round(trace.latency_s, 4),
            cost_usd=trace.cost_usd,
            attempt=attempt,
            seed=self.config.seed,
            started_at=started.isoformat(timespec="seconds"),
            code_version=self.code_version,
        )

    def _check_models(self, models: Sequence[str] | None) -> list[str]:
        models = list(models or self.config.models)
        if unknown := [m for m in models if m not in self.config.models]:
            raise ValueError(f"Models {unknown} are not in config {self.config.name!r}")
        return models

    def progress(self, models: Sequence[str] | None = None) -> dict[str, dict[str, int]]:
        """Per model: planned trials per condition, how many are done, and how many are left
        (trials saved as INFRA count as left: the next run runs them again)."""
        models = self._check_models(models)
        specs = self.plan(models)
        table: dict[str, dict[str, int]] = {}
        for model in models:
            mine = [s for s in specs if s.model == model]
            done = self.repository.completed_ids(model) & {s.trial_id for s in mine}
            row = {c.value: sum(s.condition is c for s in mine) for c in self.config.conditions}
            table[model] = {**row, "done": len(done), "left": len(mine) - len(done)}
        return table

    def _start_session(self, model: str, trials: int) -> None:
        """Record who ran what, when, and with which code, in <model>.meta.json."""
        adapter = self.adapters[model]
        meta = self.repository.read_meta(model) or {
            "run_name": self.config.name,
            "model": model,
            "model_id": adapter.model_id,
            "adapter": type(adapter).__name__,
            "usd_per_mtok": adapter.usd_per_mtok,
            "config": self.config.portable_dump(),
            "sessions": [],
        }
        meta["sessions"].append(
            {
                "started_at": self.now().isoformat(timespec="seconds"),
                "code_version": self.code_version,
                "trials_to_run": trials,
                "python": platform.python_version(),
                "packages": {p: version(p) for p in ("pandas", "pydantic", "openai", "anthropic")},
            }
        )
        self.repository.write_meta(model, meta)
