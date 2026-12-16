"""ResultsRepository: one run folder on disk.

    results/<run>/
        <model>.jsonl        one TraceRecord per line, appended by the controller
        <model>.meta.json    config, model, code version and one entry per session
        scores.jsonl         one ScoreRecord per trial, written by scripts/score_run.py

Each trace is flushed to disk as soon as its trial ends, so a crash loses at most the trial
in progress. A crash in the middle of a write leaves half a line at the end of the file: the
loader skips it, and the next append cuts it off, so that trial simply runs again.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from arl.storage.schema import SCORES_FILENAME, ScoreRecord, StopReason, TraceRecord

logger = logging.getLogger(__name__)

# Trace fields that go into the flat results table (messages and tool_calls stay in the file).
FRAME_COLUMNS = [
    "trial_id",
    "run_name",
    "model",
    "condition",
    "task_id",
    "template",
    "repeat",
    "interface_version",
    "shown_version",
    "stop_reason",
    "retries_used",
    "final_answer",
    "infra_error",
    "model_calls",
    "tool_call_count",
    "invalid_call_count",
    "input_tokens",
    "output_tokens",
    "latency_s",
    "cost_usd",
    "attempt",
    "seed",
    "started_at",
    "code_version",
    "success",
    "failure_label",
]


class ResultsRepository:
    """Reads and writes the files of one run folder."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)

    # --- traces ---------------------------------------------------------------------------

    def traces_path(self, model: str) -> Path:
        """The traces file of `model`: <model>.jsonl in the run folder."""
        return self.run_dir / f"{model}.jsonl"

    def trace_files(self) -> list[Path]:
        """Every traces file in the folder, sorted by name."""
        if not self.run_dir.is_dir():
            return []
        return sorted(p for p in self.run_dir.glob("*.jsonl") if p.name != SCORES_FILENAME)

    def append(self, record: TraceRecord) -> None:
        """Add one trace to its model's file and force it to disk."""
        path = self.traces_path(record.model)
        path.parent.mkdir(parents=True, exist_ok=True)
        _cut_partial_last_line(path)
        with path.open("a", encoding="utf-8") as f:
            f.write(record.to_json_line() + "\n")
            f.flush()
            os.fsync(f.fileno())

    def load_traces(self, model: str | None = None) -> list[TraceRecord]:
        """Load the traces of one model, or of every model. If a trial_id appears twice, the
        later line wins: that is how a re-run INFRA trial replaces its first try."""
        paths = [self.traces_path(model)] if model else self.trace_files()
        by_id: dict[str, TraceRecord] = {}
        for path in paths:
            for record in _read_traces(path):
                earlier = by_id.get(record.trial_id)
                if earlier is not None and earlier.stop_reason is not StopReason.INFRA_ERROR:
                    logger.warning(
                        "%s: trial %s appears twice; keeping the later one",
                        path.name,
                        record.trial_id,
                    )
                by_id[record.trial_id] = record
        return list(by_id.values())

    def completed_ids(self, model: str) -> set[str]:
        """Trial ids saved for `model` with an outcome: the ones a resumed run skips.

        A trial saved as INFRA has no outcome (the model server failed, not the model), so a
        resumed run runs it again and the new line replaces the old one.
        """
        return {
            record.trial_id
            for record in self.load_traces(model)
            if record.stop_reason is not StopReason.INFRA_ERROR
        }

    # --- scores ---------------------------------------------------------------------------

    @property
    def scores_path(self) -> Path:
        """The scores file: scores.jsonl in the run folder."""
        return self.run_dir / SCORES_FILENAME

    def save_scores(self, scores: Iterable[ScoreRecord]) -> None:
        """Write scores.jsonl from scratch (scoring is cheap, so it always re-scores all)."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        text = "".join(score.to_json_line() + "\n" for score in scores)
        self.scores_path.write_text(text, encoding="utf-8")

    def load_scores(self) -> dict[str, ScoreRecord]:
        """Scores by trial_id; empty if the run has not been scored yet."""
        if not self.scores_path.exists():
            return {}
        lines = self.scores_path.read_text(encoding="utf-8").splitlines()
        scores = [ScoreRecord.from_json_line(line) for line in lines if line.strip()]
        return {score.trial_id: score for score in scores}

    # --- run metadata ---------------------------------------------------------------------

    def meta_path(self, model: str) -> Path:
        """The metadata file of `model`: <model>.meta.json in the run folder."""
        return self.run_dir / f"{model}.meta.json"

    def read_meta(self, model: str) -> dict[str, Any]:
        """The metadata of `model`; empty if it has none yet."""
        path = self.meta_path(model)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def write_meta(self, model: str, meta: dict[str, Any]) -> None:
        """Write the metadata of `model`, creating the run folder if needed."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path(model).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # --- analysis -------------------------------------------------------------------------

    def to_frame(self) -> pd.DataFrame:
        """One row per trial, with its score if the run has been scored (else <NA>)."""
        return traces_to_frame(self.load_traces(), self.load_scores())


def traces_to_frame(
    records: Iterable[TraceRecord], scores: dict[str, ScoreRecord] | None = None
) -> pd.DataFrame:
    """Flatten traces (and scores) into a table with FRAME_COLUMNS."""
    scores = scores or {}
    rows = []
    for record in records:
        row = record.model_dump(mode="json", exclude={"messages", "tool_calls", "schema_version"})
        row["tool_call_count"] = len(record.tool_calls)
        row["invalid_call_count"] = sum(not call.valid for call in record.tool_calls)
        score = scores.get(record.trial_id)
        row["success"] = score.success if score else None
        row["failure_label"] = score.failure_label.value if score and score.failure_label else None
        rows.append(row)
    frame = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    return frame.astype({"success": "boolean", "cost_usd": "Float64"})


def _read_traces(path: Path) -> list[TraceRecord]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    records = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(TraceRecord.from_json_line(line))
        except ValidationError as err:
            if number == len(lines) and not text.endswith("\n"):
                logger.warning("%s: skipping a half-written last line (crash?)", path.name)
                continue
            raise ValueError(f"{path}, line {number}: not a valid trace: {err}") from err
    return records


def _cut_partial_last_line(path: Path) -> None:
    """Remove a half-written last line, left by a crash, before appending."""
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    keep = data.rfind(b"\n") + 1
    logger.warning("%s: removing a half-written last line before appending", path.name)
    with path.open("r+b") as f:
        f.truncate(keep)
