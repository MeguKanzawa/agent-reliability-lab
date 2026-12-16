"""The task record: one question, the tool calls that answer it, and its pandas answer.

Shared contract between the data side and the agent side. scripts/build_tasks.py writes these
records to data/tasks_pilot.jsonl and data/tasks_final.jsonl; the controller reads them.
tests/fixtures/tasks_sample.jsonl holds one task per template.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# The 5 question types. Each task is one of these; the names also pick the grader.
TEMPLATES = (
    "invoice_total",  # total revenue of invoice X
    "product_units",  # units of product S sold in month M
    "top_products",  # top 3 products by revenue in month M
    "customer_orders",  # invoices and total spend of customer C
    "invoice_customer",  # country of invoice X's customer, and that customer's total spend
)


class Task(BaseModel):
    """One benchmark task.

    `args` maps each tool the task needs to its v1 arguments, in call order, for example
    {"get_invoice": {"invoice_no": "567855"}, "get_customer_orders": {"customer_id": "13220"}}.
    `reference` holds the answer computed with pandas, and `grader` names how
    arl.evaluation.graders compares the model's answer with it.
    """

    # Strict: an unknown field is an error, and a task cannot change once loaded.
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(min_length=1)
    template: str
    prompt: str = Field(min_length=1)
    args: dict[str, dict[str, Any]]
    reference: dict[str, Any]
    grader: str


def load_tasks(path: str | Path) -> list[Task]:
    """Read a tasks JSONL file, one Task per non-blank line, in file order.

    Raises ValueError naming the line of a bad record or of a repeated task_id, since trial ids
    are built from task ids and must not collide.
    """
    tasks: list[Task] = []
    seen: set[str] = set()
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        # Blank lines (such as a trailing newline) are skipped, not errors.
        if not line.strip():
            continue
        try:
            task = Task.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as err:
            raise ValueError(f"{path}, line {number}: {err}") from err
        if task.task_id in seen:
            raise ValueError(f"{path}, line {number}: task_id {task.task_id!r} repeats")
        seen.add(task.task_id)
        tasks.append(task)
    return tasks
