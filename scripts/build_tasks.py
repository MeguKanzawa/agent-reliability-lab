"""Build data/tasks_pilot.jsonl and data/tasks_final.jsonl from the clean data.

    uv run python scripts/build_tasks.py

Seeds, task counts and output paths come from configs/pilot.toml and configs/full.toml. Before
writing anything it checks three things, and writes nothing if any fails:

- the reference solver's answer equals every task's reference;
- every grader accepts the solver's answer, written as the model is asked to write it;
- the two sets share no invoice, product, customer or top-products month.

Re-running gives identical files.
"""

from __future__ import annotations

import logging
import sys
import tomllib

from arl.data import reference
from arl.data.loader import PROJECT_ROOT, RAW_PATH, load_raw
from arl.data.processor import clean
from arl.data.task_builder import build_tasks, shared_values, split_pools, to_jsonl
from arl.data.tasks import TEMPLATES
from arl.evaluation.graders import answer_line, grade

# Task set name -> the run config that gives its seed, task count and output file.
CONFIGS = {"pilot": "configs/pilot.toml", "final": "configs/full.toml"}


def main() -> int:
    """Build both task sets, check them, and write them. Returns the exit code."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    df, _ = clean(load_raw(RAW_PATH))
    # Split invoices, products, customers and months into two disjoint pools first, so the
    # pilot and final sets cannot share a value.
    pools = dict(zip(("pilot", "final"), split_pools(df), strict=True))

    task_sets, paths = {}, {}
    for name, config_path in CONFIGS.items():
        config = tomllib.loads((PROJECT_ROOT / config_path).read_text())
        n_tasks = config["n_tasks"]
        # Every template gets the same number of tasks, so the total must divide evenly.
        if n_tasks % len(TEMPLATES):
            print(f"{config_path}: n_tasks {n_tasks} is not a multiple of {len(TEMPLATES)}")
            return 1
        tasks = build_tasks(df, name, n_tasks // len(TEMPLATES), config["seed"], pools[name])
        task_sets[name], paths[name] = tasks, PROJECT_ROOT / config["tasks_file"]
        print(f"{name}: {len(tasks)} tasks, seed {config['seed']}")

    # Check 1: the solver agrees with every reference.
    problems = [p for tasks in task_sets.values() for p in reference.check(tasks, df)]
    if not problems:  # grading the solver's answers only makes sense once the solver agrees
        # Check 2: each grader accepts the right answer in the ANSWER: format the model uses.
        for task in (t for tasks in task_sets.values() for t in tasks):
            result = grade(task, answer_line(reference.solve(task, df)))
            if not result.correct:
                problems.append(f"{task.task_id}: grader rejects the solver: {result.reason}")
    # Check 3: no value appears in both sets (only pools with an overlap are kept).
    shared = {pool: values for pool, values in shared_values(*task_sets.values()).items() if values}
    if shared:
        problems.append(f"pilot and final share values: {shared}")
    if problems:
        print("Not writing any file:", *problems, sep="\n  ")
        return 1
    print("Solver agrees with every task, graders accept it, and the sets share no values.")

    # Only now, with every check passed, are the files written.
    for name, tasks in task_sets.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        paths[name].write_text(to_jsonl(tasks))
        print(f"Wrote {paths[name].relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
