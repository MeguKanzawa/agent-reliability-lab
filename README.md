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

Download the Online Retail file from the UCI link above and place it in `data/raw/`.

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
