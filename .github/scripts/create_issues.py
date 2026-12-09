"""Create the work-split milestones and issues on GitHub in one go.

Needs the GitHub CLI, logged in (brew install gh && gh auth login), and the labels from
create_labels.sh. Your partner must have accepted the collaborator invite, or GitHub
refuses to assign issues to them.

    python3 .github/scripts/create_issues.py --partner <their-github-username> --dry-run
    python3 .github/scripts/create_issues.py --partner <their-github-username>

Safe to re-run: a milestone or issue whose title already exists is skipped, not duplicated.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field

MILESTONES = [
    ("Day-1 contracts", "Interfaces, sample files and repo setup, written together."),
    ("Build", "Each person builds their half against stubs and sample files."),
    ("Integration + pilot", "End-to-end check together, then the pilot, one model each."),
    ("Full run", "300 trials per model, then scoring and committing results/final/."),
    ("Submission", "README, report, slides, rehearsals and the v1.0 release."),
]

LABELS = {"data", "agents", "models", "eval", "app", "tests", "docs", "contract", "blocked"}


@dataclass
class Issue:
    key: str
    title: str
    owner: str  # "A", "B" or "Both"
    labels: list[str]
    milestone: str
    files: list[str]
    done: str
    deps: list[str] = field(default_factory=list)


ISSUES = [
    # Day-1 contracts
    Issue(
        "contract",
        "Contract PR: schemas, stubs and models/base.py",
        "Both",
        ["contract"],
        "Day-1 contracts",
        [
            "src/arl/data/schema.py",
            "src/arl/data/queries.py",
            "src/arl/data/tasks.py",
            "src/arl/models/base.py",
            "src/arl/storage/schema.py",
            "src/arl/evaluation/labels.py",
            "src/arl/agents/tools.py",
        ],
        "Every interface in the contracts table exists as a typed stub, the v1 to v2 rename "
        "for each tool is fixed, the STRESS design (fix 2 in GUIDE.md) is written in the "
        "README, and both of you approved the PR.",
    ),
    Issue(
        "cov0",
        "Lower CI coverage gate to 0 during the build",
        "B",
        ["tests"],
        "Day-1 contracts",
        [".github/workflows/ci.yml"],
        "CI passes with the stubs in place. The gate goes back to 85 in a later issue.",
    ),
    Issue(
        "board",
        "Set up labels, milestones, board and CODEOWNERS",
        "A",
        ["docs"],
        "Day-1 contracts",
        [".github/CODEOWNERS", ".github/scripts/"],
        "Labels and milestones exist, every issue is on the project board, and CODEOWNERS "
        "maps each folder to its owner.",
    ),
    Issue(
        "fixtures-a",
        "Sample data and tasks fixtures",
        "A",
        ["data", "tests"],
        "Day-1 contracts",
        ["tests/fixtures/retail_sample.csv", "tests/fixtures/tasks_sample.jsonl"],
        "About 200 real rows plus one row each of: cancellation, missing CustomerID, bad date, "
        "duplicate, negative quantity, zero price, POST. Plus 5 tasks, one per template, in "
        "the contract's task format.",
        ["contract"],
    ),
    Issue(
        "fixtures-b",
        "Sample traces fixture",
        "B",
        ["tests"],
        "Day-1 contracts",
        ["tests/fixtures/traces_sample.jsonl"],
        "About 30 traces in the contract's trace format, covering every condition, both models "
        "and every failure label. Hand-written now, regenerated with FakeAdapter later.",
        ["contract"],
    ),
    # Build: Person A
    Issue(
        "loader",
        "download_data.py and loader.py",
        "A",
        ["data"],
        "Build",
        ["scripts/download_data.py", "src/arl/data/loader.py"],
        "The download skips when the file exists and its SHA-256 matches, and fails on a bad "
        "hash. The loader reads .xlsx and .csv, and check_columns raises on a missing column.",
        ["contract"],
    ),
    Issue(
        "clean",
        "clean() steps and validate_clean()",
        "A",
        ["data"],
        "Build",
        ["src/arl/data/processor.py", "tests/test_data.py"],
        "Each step is tested alone, clean() returns the row-count report, every fixture edge "
        "case is handled, and the real file gives 522,568 rows before the gift-voucher rule.",
        ["loader", "fixtures-a"],
    ),
    Issue(
        "queries",
        "queries.py: the 4 tool functions",
        "A",
        ["data"],
        "Build",
        ["src/arl/data/queries.py", "tests/test_queries.py"],
        "Each function is tested on the fixture with hand-checked numbers and raises "
        "LookupError on an unknown ID.",
        ["clean"],
    ),
    Issue(
        "tasks",
        "build_tasks.py and reference solver",
        "A",
        ["data"],
        "Build",
        [
            "scripts/build_tasks.py",
            "src/arl/data/tasks.py",
            "data/tasks_pilot.jsonl",
            "data/tasks_final.jsonl",
        ],
        "20 pilot tasks (seed 7) and 100 final tasks (seed 42), no value shared between the "
        "two sets, and the reference solver answers all of them correctly.",
        ["queries"],
    ),
    Issue(
        "graders",
        "Graders, failure classifier and score_run.py",
        "A",
        ["eval"],
        "Build",
        [
            "src/arl/evaluation/graders.py",
            "src/arl/evaluation/classifier.py",
            "scripts/score_run.py",
        ],
        "Every sample trace gets the label it was written to have.",
        ["fixtures-b", "tasks"],
    ),
    Issue(
        "metrics",
        "Metrics with Wilson CIs",
        "A",
        ["eval"],
        "Build",
        ["src/arl/evaluation/metrics.py", "tests/test_metrics.py"],
        "Success with Wilson 95% CI, recovery rate, tokens, p50/p95 latency and cost match "
        "hand-computed values, including a zero-success cell and an all-INFRA cell.",
        ["graders"],
    ),
    Issue(
        "charts",
        "Chart functions and Data-tab chart",
        "A",
        ["app"],
        "Build",
        ["src/arl/dashboard/charts.py", "tests/test_charts.py"],
        "4 pure functions (DataFrame and filters in, Plotly figure out) plus revenue by month "
        "with a country filter, each tested.",
        ["metrics"],
    ),
    Issue(
        "gpt",
        "GPT-6 Luna adapter",
        "A",
        ["models"],
        "Build",
        ["src/arl/models/openai_adapter.py", "tests/test_openai_adapter.py"],
        "Parsing tests pass on recorded responses, timeouts raise InfraError, and one live "
        "smoke call returns a parsed tool call.",
        ["contract"],
    ),
    # Build: Person B
    Issue(
        "fake",
        "FakeAdapter",
        "B",
        ["models"],
        "Build",
        ["src/arl/models/fake.py"],
        "Replays a scripted list of turns, including a stale-name call and an InfraError.",
        ["contract"],
    ),
    Issue(
        "tools",
        "Tools v1/v2 and ToolRegistry",
        "B",
        ["agents"],
        "Build",
        ["src/arl/agents/tools.py", "src/arl/agents/registry.py", "tests/test_tools.py"],
        "The invalid-args test passes for a stale name, an out-of-range value, a wrong type "
        "and an extra field, and feedback() lists the expected fields.",
        ["contract", "fixtures-a"],
    ),
    Issue(
        "runner",
        "AgentRunner and PerturbationEngine",
        "B",
        ["agents"],
        "Build",
        ["src/arl/agents/runner.py", "src/arl/agents/trace.py", "src/arl/experiments/perturb.py"],
        "Tests pass for a retry budget of 1, the step limit, INFRA on timeout, and conditions "
        "that differ only where intended.",
        ["fake", "tools"],
    ),
    Issue(
        "controller",
        "Controller, storage and --model flag",
        "B",
        ["agents"],
        "Build",
        [
            "src/arl/experiments/config.py",
            "src/arl/experiments/controller.py",
            "src/arl/storage/repository.py",
            "scripts/run_experiment.py",
        ],
        "--model runs one model only, a run killed halfway resumes with no duplicate or "
        "missing trials, and INFRA trials are re-run up to 2 times.",
        ["runner"],
    ),
    Issue(
        "app",
        "App views and trace explorer",
        "B",
        ["app"],
        "Build",
        ["app.py", "src/arl/dashboard/views.py"],
        "Tabs, filters, trace explorer and 'Run one task LIVE' work on the sample traces. "
        "Placeholder figures are swapped for charts.py once it merges.",
        ["fixtures-b"],
    ),
    Issue(
        "qwen",
        "Qwen3.5-4B adapter and GPU server",
        "B",
        ["models"],
        "Build",
        ["src/arl/models/qwen_adapter.py", "tests/test_qwen_adapter.py"],
        "The server runs (vLLM on the course cluster or Colab), parsing tests pass on recorded "
        "responses, and one live smoke call returns a parsed tool call.",
        ["contract"],
    ),
    # Integration + pilot
    Issue(
        "integration",
        "Integration check: run, save, score, app",
        "Both",
        ["tests"],
        "Integration + pilot",
        [],
        "The 5 sample tasks run end to end on FakeAdapter and on both real models, are scored, "
        "and show in the app.",
        ["controller", "graders", "charts", "app", "gpt", "qwen"],
    ),
    Issue(
        "cov85",
        "Raise coverage gate back to 85",
        "B",
        ["tests"],
        "Integration + pilot",
        [".github/workflows/ci.yml"],
        "CI enforces --cov-fail-under=85 and passes.",
        ["integration"],
    ),
    Issue(
        "pilot-gpt",
        "GPT-6 Luna pilot (180 trials)",
        "A",
        ["models"],
        "Integration + pilot",
        ["results/scratch/pilot/"],
        "180 trials saved, at least 10 transcripts read per condition, task and grader fixes "
        "merged, and the full run's cost estimate is in the README.",
        ["integration"],
    ),
    Issue(
        "pilot-qwen",
        "Qwen3.5-4B pilot (180 trials)",
        "B",
        ["models"],
        "Integration + pilot",
        ["results/scratch/pilot/"],
        "180 trials saved, at least 10 transcripts read per condition, and any task or grader "
        "problems filed as issues for Person A.",
        ["integration"],
    ),
    # Full run
    Issue(
        "full-gpt",
        "GPT-6 Luna full run (300 trials)",
        "A",
        ["models"],
        "Full run",
        ["results/final/gpt-6-luna.jsonl"],
        "300 trials, each saved or labelled INFRA.",
        ["pilot-gpt"],
    ),
    Issue(
        "full-qwen",
        "Qwen3.5-4B full run (300 trials)",
        "B",
        ["models"],
        "Full run",
        ["results/final/qwen3.5-4b.jsonl"],
        "300 trials, each saved or labelled INFRA.",
        ["pilot-qwen"],
    ),
    Issue(
        "score",
        "Score both runs and commit results/final/",
        "A",
        ["eval"],
        "Full run",
        ["results/final/"],
        "Every trial is scored or labelled INFRA, and the run metadata (models, date, config, "
        "code version) is committed.",
        ["full-gpt", "full-qwen"],
    ),
    # Submission
    Issue(
        "readme",
        "README: setup, results, limitations, AI tools, contributions",
        "Both",
        ["docs"],
        "Submission",
        ["README.md"],
        "A classmate can clone the repo and open the dashboard by following the README alone.",
        ["score"],
    ),
    Issue(
        "report-a",
        "Report: data processing and visualization sections",
        "A",
        ["docs"],
        "Submission",
        [],
        "Both sections written, with the before/after row-count table and the 4 charts.",
        ["score"],
    ),
    Issue(
        "report-b",
        "Report: architecture and testing sections",
        "B",
        ["docs"],
        "Submission",
        [],
        "Both sections written, with the diagrams, tests by category and coverage %.",
        ["score"],
    ),
    Issue(
        "slides",
        "Slides, two timed rehearsals and v1.0 release",
        "Both",
        ["docs"],
        "Submission",
        [],
        "The 13-slide deck has real numbers, two rehearsals ran at 15:00 or less, and v1.0 is "
        "tagged and released.",
        ["readme", "report-a", "report-b"],
    ),
]


def gh(*args: str) -> str:
    """Run a gh command and return its stdout, exiting with its error message on failure."""
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"gh {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def check_plan() -> None:
    """Catch typos in the plan above before anything is sent to GitHub."""
    keys = [issue.key for issue in ISSUES]
    if len(keys) != len(set(keys)):
        sys.exit("duplicate issue key in ISSUES")
    milestone_titles = {title for title, _ in MILESTONES}
    seen: set[str] = set()
    for issue in ISSUES:
        if issue.owner not in {"A", "B", "Both"}:
            sys.exit(f"{issue.key}: owner must be A, B or Both")
        if issue.milestone not in milestone_titles:
            sys.exit(f"{issue.key}: unknown milestone {issue.milestone!r}")
        if unknown := set(issue.labels) - LABELS:
            sys.exit(f"{issue.key}: unknown labels {sorted(unknown)}")
        if later := [dep for dep in issue.deps if dep not in seen]:
            sys.exit(f"{issue.key}: depends on {later}, which must be listed before it")
        seen.add(issue.key)


def body(issue: Issue, owners: dict[str, str], numbers: dict[str, int]) -> str:
    """Write the issue description: owner, files, done-when and dependencies."""
    owner = {
        "A": f"Person A ({owners['A']})",
        "B": f"Person B ({owners['B']})",
        "Both": f"Both ({owners['A']} and {owners['B']})",
    }[issue.owner]
    files = ", ".join(f"`{path}`" for path in issue.files) or "none"
    deps = ", ".join(f"#{numbers[dep]}" if dep in numbers else dep for dep in issue.deps)
    return (
        f"**Owner:** {owner}\n\n"
        f"**Files:** {files}\n\n"
        f"**Done when:** {issue.done}\n\n"
        f"**Depends on:** {deps or 'nothing'}\n\n"
        "Close this from the pull request that finishes it: write `Closes #<this number>` "
        "in the PR description."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--partner", required=True, help="Person B's GitHub username")
    parser.add_argument("--me", help="Person A's GitHub username (default: the gh login)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, change nothing")
    args = parser.parse_args()
    check_plan()

    if args.dry_run:
        me = args.me or "<your-login>"
        owners = {"A": me, "B": args.partner}
        print(f"Would create {len(MILESTONES)} milestones and {len(ISSUES)} issues:\n")
        numbers = {issue.key: i for i, issue in enumerate(ISSUES, start=1)}
        for title, _ in MILESTONES:
            print(f"== {title}")
            for issue in (i for i in ISSUES if i.milestone == title):
                deps = ", ".join(f"#{numbers[d]}" for d in issue.deps) or "-"
                print(
                    f"  #{numbers[issue.key]:<3} [{issue.owner:<4}] {issue.title}  (deps: {deps})"
                )
        print("\nIssue numbers are placeholders; GitHub assigns the real ones.")
        print("\nExample body:\n")
        print(body(ISSUES[6], owners, numbers))
        return

    repo = gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner")
    me = args.me or gh("api", "user", "--jq", ".login")
    owners = {"A": me, "B": args.partner}

    check = subprocess.run(
        ["gh", "api", f"repos/{repo}/collaborators/{args.partner}"], capture_output=True
    )
    if check.returncode != 0:
        sys.exit(f"{args.partner} is not a collaborator on {repo} yet (or the invite is pending).")

    label_list = json.loads(gh("label", "list", "--limit", "200", "--json", "name"))
    existing_labels = {label["name"] for label in label_list}
    if missing := LABELS - existing_labels:
        sys.exit(f"missing labels {sorted(missing)}: run bash .github/scripts/create_labels.sh")

    milestones = json.loads(gh("api", f"repos/{repo}/milestones?state=all", "--paginate"))
    have = {m["title"] for m in milestones}
    for title, description in MILESTONES:
        if title in have:
            print(f"skip milestone  {title} (exists)")
            continue
        gh(
            "api",
            f"repos/{repo}/milestones",
            "-f",
            f"title={title}",
            "-f",
            f"description={description}",
        )
        print(f"made milestone  {title}")

    issues = json.loads(
        gh("issue", "list", "--state", "all", "--limit", "500", "--json", "number,title")
    )
    by_title = {i["title"]: i["number"] for i in issues}
    numbers: dict[str, int] = {}
    for issue in ISSUES:
        if issue.title in by_title:
            numbers[issue.key] = by_title[issue.title]
            print(f"skip issue #{numbers[issue.key]:<4} {issue.title} (exists)")
            continue
        assignees = [me, args.partner] if issue.owner == "Both" else [owners[issue.owner]]
        cmd = ["issue", "create", "--title", issue.title, "--milestone", issue.milestone]
        cmd += ["--body", body(issue, owners, numbers)]
        for label in issue.labels:
            cmd += ["--label", label]
        for login in assignees:
            cmd += ["--assignee", login]
        url = gh(*cmd)
        numbers[issue.key] = int(url.rstrip("/").rsplit("/", 1)[-1])
        print(f"made issue #{numbers[issue.key]:<4} {issue.title}")

    print(f"\nDone: https://github.com/{repo}/issues")


if __name__ == "__main__":
    main()
