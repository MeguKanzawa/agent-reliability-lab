# Agent Reliability Lab

![CI](https://github.com/OWNER/agent-reliability-lab/actions/workflows/ci.yml/badge.svg)

A Python app that tests whether LLM agents keep using tools correctly when a tool's interface changes, and whether a structured error plus one retry restores reliability, at what cost. CS5130 Fall 2026 final project.

**Team:** Pınar Aksoy · TEAMMATE NAME

## What it does

Two models answer questions about the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) by calling tools. Each task runs under three conditions:

| Condition | Tool interface | On an invalid call |
| --- | --- | --- |
| BASELINE | original (v1) | trial fails |
| STRESS | one parameter renamed (v2) | trial fails |
| RECOVERY | one parameter renamed (v2) | structured error, then exactly one retry |

Every answer is graded against ground truth computed with pandas. Results are shown in a Streamlit dashboard.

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
uv run streamlit run app.py   # dashboard
uv run pytest -q              # tests
```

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
results/final/    the recorded 600-trial run
tests/            pytest suite; all model calls mocked
```

## Results

TODO after the full run.

## Limitations

TODO.

## AI tools used

TODO: which tools helped, and how their output was checked.

## Contributions

TODO: who built what.
