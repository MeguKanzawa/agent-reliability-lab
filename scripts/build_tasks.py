"""Build data/tasks_pilot.jsonl and data/tasks_final.jsonl from the clean data.

    uv run python scripts/build_tasks.py

Seeds, task counts and output paths come from configs/pilot.toml and configs/full.toml. Before
writing anything it checks that the reference solver agrees with every task and that the two
sets share no invoice, product, customer or top-products month; it writes nothing if either
check fails. Re-running gives identical files.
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

CONFIGS = {"pilot": "configs/pilot.toml", "final": "configs/full.toml"}


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    df, _ = clean(load_raw(RAW_PATH))
    pools = dict(zip(("pilot", "final"), split_pools(df), strict=True))

    task_sets, paths = {}, {}
    for name, config_path in CONFIGS.items():
        config = tomllib.loads((PROJECT_ROOT / config_path).read_text())
        n_tasks = config["n_tasks"]
        if n_tasks % len(TEMPLATES):
            print(f"{config_path}: n_tasks {n_tasks} is not a multiple of {len(TEMPLATES)}")
            return 1
        tasks = build_tasks(df, name, n_tasks // len(TEMPLATES), config["seed"], pools[name])
        task_sets[name], paths[name] = tasks, PROJECT_ROOT / config["tasks_file"]
        print(f"{name}: {len(tasks)} tasks, seed {config['seed']}")

    problems = [p for tasks in task_sets.values() for p in reference.check(tasks, df)]
    shared = {pool: values for pool, values in shared_values(*task_sets.values()).items() if values}
    if shared:
        problems.append(f"pilot and final share values: {shared}")
    if problems:
        print("Not writing any file:", *problems, sep="\n  ")
        return 1
    print("Reference solver agrees with every task; the two sets share no values.")

    for name, tasks in task_sets.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        paths[name].write_text(to_jsonl(tasks))
        print(f"Wrote {paths[name].relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
