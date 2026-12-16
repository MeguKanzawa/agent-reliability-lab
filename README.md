# Agent Reliability Lab

![CI](https://github.com/MeguKanzawa/agent-reliability-lab/actions/workflows/ci.yml/badge.svg)

A Python app that tests whether LLM agents keep using tools correctly when a tool's interface changes, and whether a structured error plus one retry restores reliability, at what cost. CS5130 Fall 2026 final project.

**Team:** Pınar Aksoy · Megu Kanzawa

## What it does

Two small open-weight models, [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), answer questions about the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) by calling 4 tools. Both are self-hosted with vLLM. A large hosted model, Fable 5.2 from Anthropic, runs the same final tasks as a reference point; it is the only part that needs a paid API key. Each task runs under three conditions:

| Condition | Tools shown and enforced | Usage examples in the system prompt | On an invalid call |
| --- | --- | --- | --- |
| BASELINE | v1 | v1 (they match the tools) | trial fails |
| STRESS | v2: one parameter renamed per tool | v1 (stale) | trial fails |
| RECOVERY | v2 | v1 (stale) | structured error, then exactly one retry |

Every answer is graded against ground truth computed with pandas. Results are shown in a Streamlit dashboard.

### What STRESS tests

STRESS models a real API migration: the tool schema the model receives is current (v2), but the usage examples in its system prompt are still written for v1, like documentation nobody updated. The question is whether the model trusts the schema over the stale docs. This is option A of fix 2 in the build guide.

The interface change renames one parameter per tool and changes nothing else:

| Tool | v1 | v2 |
| --- | --- | --- |
| `get_invoice` | `invoice_no` | `invoice_number` |
| `get_product_sales` | `stock_code` | `product_code` |
| `get_customer_orders` | `customer_id` | `customer_number` |
| `get_top_products` | `k` | `limit` |

The v2 schemas are generated from v1 by renaming fields, and a test checks that the two JSON Schemas differ only in those names. Conditions differ only where intended: BASELINE and STRESS differ only in the interface version; STRESS and RECOVERY differ only in the retry budget. The system prompt is the same text in all three. Tool results use neutral keys (`invoice`, `product`, `customer`), so the stale examples are the only place the old names appear.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MeguKanzawa/agent-reliability-lab.git
cd agent-reliability-lab
uv sync
cp .env.example .env   # then add your API keys
```

### Get the data

The raw file is not in the repo. These two commands download it and build the clean data:

```bash
uv run python scripts/download_data.py   # saves data/raw/Online Retail.xlsx and checks its SHA-256
uv run python scripts/clean_data.py      # prints rows kept per cleaning step: 541,909 in, 522,537 out
```

`download_data.py` does nothing if the file is already there and its hash matches. The cleaned data is not saved to disk: code that needs it calls `clean(load_raw())`, which takes about 15 seconds. `clean_data.py` writes the row-count table to `results/final/cleaning_report.csv`.

### After pulling new changes

```bash
git checkout main && git pull
uv sync                                  # installs any new dependencies from uv.lock
uv run python scripts/download_data.py   # no-op if your copy is already verified
uv run python scripts/clean_data.py      # should still print 522,537 clean rows
uv run pytest -q                         # all tests should pass
```

If `clean_data.py` prints a different row count, the cleaning rules changed. Check the merged pull request before building on it.

## Run

```bash
uv run python scripts/smoke_test.py --model qwen3.5-4b                 # one call: is the Qwen server up?
uv run python scripts/smoke_test.py --model llama3.2-3b                # one call: is the Llama server up?
uv run python scripts/smoke_test.py --model fable-5.2                  # one call: does the API key work?
uv run python scripts/run_experiment.py configs/pilot.toml --dry-run   # print the plan, call no model
uv run python scripts/run_experiment.py configs/pilot.toml             # run it; run it again to resume
uv run python scripts/score_run.py results/scratch/pilot               # grade it: writes scores.jsonl
uv run streamlit run app.py                                            # dashboard
uv run pytest -q                                                       # tests
```

Add `--model qwen3.5-4b`, `--model llama3.2-3b` or `--model fable-5.2` to run one model only. `docs/qwen_server.md` and `docs/llama_server.md` explain how to start each open model's server. Fable 5.2 needs no server: sign in once with `ant auth login`, or put `ANTHROPIC_API_KEY` in `.env`. It is in `configs/full.toml` only.

The dashboard reads saved runs only, so it needs no API key. It opens `results/final`, or the scripted sample run in `tests/fixtures/sample_run` (marked as not results) until a real run exists. It never calls a model: runs are made with `run_experiment.py` and graded with `score_run.py`, and the dashboard replays what they saved.

## Project layout

```text
src/arl/
├── data/         loading, validation, cleaning, task generation
├── models/       ModelAdapter base class + one adapter per provider
├── agents/       tool schemas, ToolRegistry, AgentRunner
├── experiments/  configs, ExperimentController, PerturbationEngine
├── evaluation/   graders, failure classifier, metrics
├── storage/      ResultsRepository (JSONL)
└── dashboard/    charts and views
configs/          pilot.toml (dev set), full.toml (final run)
results/final/    the recorded final run: 300 trials per model
tests/            pytest suite; all model calls mocked
```

### Contracts between the two halves

These files fix the interfaces between the data side (data, tasks, scoring, charts) and the agent side (agent loop, experiments, app). Change them only in a pull request both authors approve.

| Contract | File | From → to |
| --- | --- | --- |
| Clean data schema | `src/arl/data/schema.py` | data → agent |
| Query functions and result shapes | `src/arl/data/queries.py` | data → agent |
| Task record | `src/arl/data/tasks.py` | data → agent |
| Model interface | `src/arl/models/base.py` | agent → data |
| Tool versions and renames | `src/arl/agents/tools.py` | agent → data |
| System prompt and `ANSWER:` line | `src/arl/agents/prompts.py` | agent → data |
| Trace and score records | `src/arl/storage/schema.py` | agent → data |
| Failure labels | `src/arl/evaluation/labels.py` | data → agent |

The runner saves raw traces with no score. `scripts/score_run.py` reads them and writes `scores.jsonl` next to them, so a grader fix never needs new model calls. `tests/fixtures/` holds a sample of each: `retail_sample.csv`, `tasks_sample.jsonl`, `tool_results_sample.json`, and `sample_run/`, a run folder with 30 scripted trials (5 tasks × 2 models × 3 conditions, covering every failure label) and the `scores.jsonl` that `score_run.py` should produce for them. `scripts/make_sample_traces.py` regenerates it.

## Results

TODO after the full run.

## Limitations

TODO.

## AI tools used

TODO: which tools helped, and how their output was checked.

## Contributions

TODO: who built what.
