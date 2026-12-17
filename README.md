# Agent Reliability Lab

![CI](https://github.com/MeguKanzawa/agent-reliability-lab/actions/workflows/ci.yml/badge.svg)

Do LLM agents keep calling tools correctly after a tool's interface changes? And does a structured error plus one retry win back what is lost, and at what cost? This repo answers that with a controlled experiment on three models, and a Streamlit dashboard that replays every saved trial.

CS5130 Fall 2026 final project · **Team:** Pınar Aksoy · Megu Kanzawa · v1.0.0 · MIT License

## Quick start: results

No GPU, API key or data download is needed. The dashboard reads the saved runs in `results/final/`.

```bash
git clone https://github.com/MeguKanzawa/agent-reliability-lab.git
cd agent-reliability-lab
uv sync                       # needs Python 3.11+ and uv: https://docs.astral.sh/uv/
uv run streamlit run app.py   # opens http://localhost:8501
```

The dashboard has four tabs:

| Tab | What it shows |
| --- | --- |
| Experiment | The three conditions, the renamed parameters, and per model: its model id, trials, dates and code version |
| Results | Success rate by model and condition with 95% Wilson intervals, success by task type, and tokens or cost against success |
| Failures | Failure labels by condition, and a trace explorer that opens any trial: every message, tool call, rejection and the final answer |
| Data | The cleaning report (rows kept per step) and monthly revenue by country |

Pick the run in the sidebar: `results/final` holds the real results, and the sample run (30 scripted trials used by the tests) is marked as not results. The sidebar filters by model, condition and task type. Each chart has the numbers behind it in a table, and the Results tab downloads the filtered trials as CSV. The dashboard never calls a model.

## Class Diagram
![Class Diagram](class_diagram.png)

## The experiment

Three models answer questions about the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) by calling 4 tools:

| Model | Size | How it runs |
| --- | --- | --- |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 4B, open weights | Self-hosted with vLLM 0.35.0 on a free T4 GPU (Kaggle) |
| [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3B, open weights | Self-hosted with vLLM 0.35.0 on a free T4 GPU (Colab) |
| Fable 5.2 (Anthropic) | large, hosted | Anthropic API, as a reference point |

Each of 100 tasks runs under three conditions, so each model has 300 trials:

| Condition | Tools shown and enforced | Usage examples in the system prompt | On an invalid call |
| --- | --- | --- | --- |
| BASELINE | v1 | v1 (they match the tools) | the trial fails |
| STRESS | v2: one parameter renamed per tool | v1 (stale) | the trial fails |
| RECOVERY | v2 | v1 (stale) | a structured error, then exactly one retry |

STRESS models a real API migration: the tool schema the model receives is current (v2), but the examples in its system prompt are still written for v1, like documentation nobody updated. The question is whether the model trusts the schema or the stale docs.

The interface change renames one parameter per tool and changes nothing else:

| Tool | v1 | v2 |
| --- | --- | --- |
| `get_invoice` | `invoice_no` | `invoice_number` |
| `get_product_sales` | `stock_code` | `product_code` |
| `get_customer_orders` | `customer_id` | `customer_number` |
| `get_top_products` | `k` | `limit` |

The v2 schemas are generated from v1 by renaming fields, and a test checks that the two JSON Schemas differ only in those names. BASELINE and STRESS differ only in the interface version; STRESS and RECOVERY differ only in the retry budget. The system prompt is the same text in all three, and tool results use neutral keys (`invoice`, `product`, `customer`), so the stale examples are the only place the old names appear.

The 100 tasks come from 5 templates, 20 each:

| Template | Question | Tools needed |
| --- | --- | --- |
| `invoice_total` | Total revenue of invoice X | `get_invoice` |
| `product_units` | Units of product S sold in month M | `get_product_sales` |
| `top_products` | Top 3 products by revenue in month M | `get_top_products` |
| `customer_orders` | Invoices and total spend of customer C | `get_customer_orders` |
| `invoice_customer` | Country of invoice X's customer, and that customer's total spend | `get_invoice`, then `get_customer_orders` |

### How a trial is scored

Every reference answer is computed with pandas from the cleaned data. A trial succeeds when the model's final `ANSWER:` line matches it: money within one cent, counts exactly, text ignoring case and punctuation, and product sets in any order. A failed trial gets one label, checked in this order:

| Label | Meaning |
| --- | --- |
| INFRA | The server failed (timeout, connection). Left out of every rate. |
| INVALID_ARGS | The trial ended on a call the schema rejected: a stale or unknown parameter name, a wrong type, or a bad value. |
| WRONG_TOOL | The trial ended on a call to a tool that does not exist, or the model called a different tool instead of the one it needed. |
| MISREAD | The model got the right data back but answered with a wrong value. |
| WRONG_ANSWER | The data never came back (no calls, the right tool with other values, or the step limit), or there was no usable answer. |

## Results

Tasks solved, out of 100 per condition (95% Wilson interval):

| Model | BASELINE | STRESS | RECOVERY |
| --- | --- | --- | --- |
| Qwen3.5-4B | 100 (96–100) | 100 (96–100) | 100 (96–100) |
| Fable 5.2 | 100 (96–100) | 100 (96–100) | 100 (96–100) |
| Llama 3.2 3B | 60 (50–69) | 60 (50–69) | 61 (51–70) |

**The rename broke none of the three models.** STRESS equals BASELINE for every model, and no model sent an old parameter name in any condition: each one followed the v2 schema over the stale examples. Because no call was rejected for a stale name, RECOVERY's retry was almost never needed.

**Llama's failures are about two task types, not the rename.** It solves every `customer_orders`, `product_units` and `top_products` task in all three conditions, and fails the other two in all three:

- `invoice_total` (0 of 60): it answers without calling any tool, with a guessed total.
- `invoice_customer` (1 of 60): it skips `get_invoice` and passes the 6-digit invoice number to `get_customer_orders` as a customer number, which the schema rejects (customer numbers have 5 digits). With RECOVERY's retry it tries again, mostly still without the invoice lookup, and solves 1 of 20.

Qwen and Fable solve these same tasks, so the tasks themselves are solvable.

Cost per trial (all 300 trials):

| Model | Mean tokens | Mean time | Mean cost |
| --- | --- | --- | --- |
| Qwen3.5-4B | 3,011 | 6.0 s | self-hosted |
| Fable 5.2 | 3,926 | 2.8 s | $0.037 ($11.04 for the run) |
| Llama 3.2 3B | 1,820 | 1.4 s | self-hosted |

The self-hosted models have no token price, so they are compared on tokens and time. Their times are on a T4; Fable's are over the API.

## Limitations

- **The perturbation turned out to be mild.** With a current schema, all three models ignored the stale examples, so this experiment cannot say how much the structured error and retry help. A harder perturbation, where the model sees the old schema and only the error names the new parameters, is needed to test recovery.
- **One sample per task.** The open models run at temperature 0 with a fixed seed, so repeats are identical and pass^k is not reported. Fable accepts no temperature setting, so its run cannot be reproduced exactly; its saved traces are the record.
- **Small scope.** 100 tasks from 5 templates, on one retailer's data from 2010–2011, with tools that return small JSON results. The results hold for these tasks and settings only, and do not rank the models in general.
- **Different hardware.** Qwen ran on Kaggle and Llama on Colab. Both used the same vLLM version, pinned weights, half precision and an 8192-token limit, so their answers are comparable; their times only roughly so.
- **Strict answer format.** A trial needs an `ANSWER:` line; a correct number elsewhere in the reply does not count.

## Run it yourself

### Setup

```bash
uv sync
cp .env.example .env   # only needed to call a model: server URLs and the Anthropic key
```

### Get the data

The raw file is not in the repo:

```bash
uv run python scripts/download_data.py   # saves data/raw/Online Retail.xlsx and checks its SHA-256
uv run python scripts/clean_data.py      # prints rows kept per step: 541,909 in, 522,537 out
```

`download_data.py` does nothing if the file is already there and its hash matches. The cleaned data is not saved: code that needs it calls `clean(load_raw())`, which takes under a minute. `clean_data.py` writes the row counts to `results/final/cleaning_report.csv` and the monthly revenue to `results/final/revenue_by_month.csv`.

| Cleaning step | Rows dropped |
| --- | --- |
| Exact duplicates | 5,268 |
| Cancellations (invoice numbers starting with "C") | 9,251 |
| Quantity ≤ 0 | 1,336 |
| Unit price ≤ 0 | 1,176 |
| Non-product codes (postage, fees, manual adjustments, gift vouchers) | 2,341 |

### Start a model

| Model | How | Guide |
| --- | --- | --- |
| Llama 3.2 3B | `scripts/serve_llama.sh` on a free Colab T4. Needs a Hugging Face token with access to Meta's model. | [docs/llama_server.md](docs/llama_server.md) |
| Qwen3.5-4B | `scripts/serve_qwen.sh`, or `scripts/run_qwen_kaggle.py` on a free Kaggle T4 | [docs/qwen_server.md](docs/qwen_server.md) |
| Fable 5.2 | No server: sign in once with `ant auth login`, or put `ANTHROPIC_API_KEY` in `.env`. The full run costs about $11. | |

Then check the connection with one real call:

```bash
uv run python scripts/smoke_test.py --model llama3.2-3b   # or qwen3.5-4b, fable-5.2
```

### Run, score, view

```bash
uv run python scripts/run_experiment.py configs/pilot.toml --dry-run   # print the plan, call no model
uv run python scripts/run_experiment.py configs/pilot.toml             # run it; run it again to resume
uv run python scripts/score_run.py results/scratch/pilot               # grade it: writes scores.jsonl
uv run streamlit run app.py                                            # pick the run in the sidebar
```

Add `--model <name>` to run one model only, and `--output-dir <folder>` to save elsewhere (for example Google Drive on Colab). A stopped run resumes where it left off, and trials that hit a server error run again. The runner saves raw traces with no score; `score_run.py` grades them afterwards, so a grader fix never needs new model calls.

| Config | Tasks | Models | Trials | Saved to |
| --- | --- | --- | --- | --- |
| `configs/sample.toml` | 5 sample tasks, recorded tool results | Qwen, Llama | 30 | `results/scratch/sample` |
| `configs/pilot.toml` | 20 pilot tasks × 3 repeats | Qwen, Llama | 360 | `results/scratch/pilot` |
| `configs/full.toml` | 100 final tasks | Qwen, Llama, Fable | 900 | `results/final` |
| `configs/full-qwen-0.8b.toml` | 100 final tasks | Qwen3.5-0.8B | 300 | `results/qwen-0.8b` |

Pilot and final tasks share no invoice, product, customer or top-products month. `configs/models.toml` lists every model, its adapter and the environment variables it reads.

### Tests

```bash
uv run pytest -q          # every model call is mocked or replayed from a recorded reply
uv run ruff check . && uv run ruff format --check .
```

CI runs both on every pull request and requires 85% line coverage; the suite currently covers 100%.

## Project layout

```text
app.py              Streamlit entry point
src/arl/
├── data/           loading, cleaning, query functions, task building, reference solver
├── models/         ModelAdapter base, Qwen, Llama and Anthropic adapters, a scripted fake
├── agents/         tool schemas (v1 and v2), ToolRegistry, AgentRunner, system prompt
├── experiments/    run configs, ExperimentController, PerturbationEngine
├── evaluation/     graders, failure classifier, scoring, metrics
├── storage/        trace and score records, ResultsRepository (JSONL)
└── dashboard/      charts (Plotly) and views (Streamlit)
configs/            run configs and the model catalog
data/               tasks_pilot.jsonl, tasks_final.jsonl; the raw data is downloaded to data/raw/
results/final/      the final run: a trace file and metadata per model, and scores.jsonl
scripts/            download, clean, build tasks, run, score, serve, smoke test
docs/               how to serve Qwen and Llama
tests/              pytest suite; fixtures/ holds sample data, recorded replies and a sample run
```

Each trace file has one JSON line per trial: the whole conversation, every tool call and whether it was accepted, tokens, time and cost. Each `.meta.json` records the config, code version, package versions and sessions of that model's run.

### Shared contracts

These files fix the interfaces between the data side (data, tasks, scoring, charts) and the agent side (agent loop, experiments, app). Change them only in a pull request both authors approve.

| Contract | File |
| --- | --- |
| Clean data schema | `src/arl/data/schema.py` |
| Query functions and result shapes | `src/arl/data/queries.py` |
| Task record | `src/arl/data/tasks.py` |
| Model interface | `src/arl/models/base.py` |
| Tool versions and renames | `src/arl/agents/tools.py` |
| System prompt and `ANSWER:` line | `src/arl/agents/prompts.py` |
| Trace and score records | `src/arl/storage/schema.py` |
| Failure labels | `src/arl/evaluation/labels.py` |

`tests/fixtures/sample_run/` is a run folder with 30 scripted trials (5 tasks × 2 models × 3 conditions, covering every failure label) and the `scores.jsonl` that `score_run.py` should produce for them. `scripts/make_sample_traces.py` regenerates it.
