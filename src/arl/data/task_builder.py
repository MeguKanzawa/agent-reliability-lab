"""Generate benchmark tasks from the clean data, with answers computed by pandas.

Each template picks values that give one clear answer, and computes the reference answer with
its own pandas group-bys, independent of arl.data.queries. The reference solver
(arl.data.reference) then answers every task through the query functions, as a model would; the
two must agree.

The pilot and final sets never share an invoice, product, customer or top-products month:
split_pools() divides every pool between them before any task is drawn. Values from the system
prompt's usage examples (arl.agents.prompts.DOC_EXAMPLES) are never used, so the stale docs
never contain part of an answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from arl.agents.prompts import DOC_EXAMPLES
from arl.data.tasks import TEMPLATES, Task

LAST_FULL_MONTH = "2011-11"  # the data stops on 2011-12-09, so December 2011 is partial
TOP_K_CHOICES = (2, 3, 4, 5)  # the k values a top_products task may ask for
SPLIT_SEED = 2026  # fixed, so the pilot/final split is the same on every build
MIN_INVOICE_LINES = 2  # a one-line invoice's total is just its line, which is too easy

# The question asked for each template; the {placeholders} are filled from the task's values.

PROMPTS = {
    "invoice_total": "What was the total revenue of invoice {invoice}?",
    "product_units": "How many units of product {product} were sold in {month}?",
    "top_products": (
        "Which {k} products had the highest revenue in {month}? Give their stock codes."
    ),
    "customer_orders": (
        "How many invoices did customer {customer} place, and what was their total spend?"
    ),
    "invoice_customer": (
        "Which country is the customer on invoice {invoice} from, and what is that "
        "customer's total spend?"
    ),
}
# How arl.evaluation.graders compares each template's answer with its reference.
GRADERS = {
    "invoice_total": "number",
    "product_units": "integer",
    "top_products": "set",
    "customer_orders": "fields",
    "invoice_customer": "fields",
}

# Which pool each tool parameter draws from. "k" is a count, not an entity.
PARAMETER_POOLS = {
    "invoice_no": "invoices",
    "stock_code": "products",
    "customer_id": "customers",
    "month": "months",
}


@dataclass(frozen=True)
class Pools:
    """The values one task set may use."""

    invoices: frozenset[str]
    products: frozenset[str]
    customers: frozenset[str]
    months: frozenset[str]


def doc_values() -> dict[str, set[str]]:
    """Values that appear in the system prompt's usage examples, by pool."""
    values: dict[str, set[str]] = {pool: set() for pool in PARAMETER_POOLS.values()}
    # Collect each example argument under its pool; "k" has no pool and is skipped.
    for args in DOC_EXAMPLES.values():
        for name, value in args.items():
            if name in PARAMETER_POOLS:
                values[PARAMETER_POOLS[name]].add(str(value))
    return values


def usable_months(df: pd.DataFrame) -> list[str]:
    """Full months in the data, minus any month the usage examples show."""
    months = sorted(m for m in df["Month"].unique() if m <= LAST_FULL_MONTH)
    return [m for m in months if m not in doc_values()["months"]]


def _shuffled(values: list[str], seed: int) -> list[str]:
    """`values` in a random order that depends only on `seed` and the set of values.

    Sorting first removes any dependence on the input order (such as row order in the data).
    """
    return pd.Series(sorted(values), dtype=object).sample(frac=1, random_state=seed).tolist()


def split_pools(
    df: pd.DataFrame, pilot_share: float = 0.25, pilot_months: int = 3, seed: int = SPLIT_SEED
) -> tuple[Pools, Pools]:
    """Divide invoices, products, customers and months between the pilot and final sets.

    Returns (pilot, final). The two never overlap, so no value is tuned on in the pilot and
    then scored in the final run.
    """
    doc = doc_values()

    def split(values: list[str], pool: str, n_pilot: int | None = None) -> tuple[set, set]:
        """Shuffle one pool, minus the usage-example values, and cut it into (pilot, final).

        The pilot gets `pilot_share` of the values, or exactly `n_pilot` when given.
        """
        kept = _shuffled([v for v in values if v not in doc[pool]], seed)
        cut = round(len(kept) * pilot_share) if n_pilot is None else n_pilot
        return set(kept[:cut]), set(kept[cut:])

    # Months are few, so the pilot gets a fixed number of them rather than a share.
    invoices = split(df["InvoiceNo"].unique().tolist(), "invoices")
    products = split(df["StockCode"].unique().tolist(), "products")
    customers = split(df["CustomerID"].dropna().unique().tolist(), "customers")
    months = split(usable_months(df), "months", n_pilot=pilot_months)
    # Each split is a (pilot, final) pair: take item 0 of every pair, then item 1.
    pilot, final = (
        Pools(*(frozenset(pair[i]) for pair in (invoices, products, customers, months)))
        for i in (0, 1)
    )
    return pilot, final


# --- candidates: every value a template could use, with its answer -------------------------


def invoice_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Invoices with at least 2 lines: their total revenue and customer (or <NA>)."""
    # One row per invoice: how many lines it has, its total, and its customer (the same on
    # every line of an invoice, so first() is enough).
    g = df.groupby("InvoiceNo")
    table = pd.DataFrame(
        {
            "lines": g.size(),
            "total_revenue": g["Revenue"].sum().round(2),
            "customer": g["CustomerID"].first(),
        }
    ).reset_index()
    return table[table["lines"] >= MIN_INVOICE_LINES].sort_values("InvoiceNo")


def customer_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Customers from a single country: invoice count, total spend and country."""
    # Sales with no CustomerID belong to no customer.
    rows = df[df["CustomerID"].notna()]
    # One row per customer. A customer seen in several countries is dropped below, so the
    # country in the answer is never a judgment call.
    g = rows.groupby("CustomerID")
    table = pd.DataFrame(
        {
            "countries": g["Country"].nunique(),
            "country": g["Country"].first(),
            "invoices": g["InvoiceNo"].nunique(),
            "total_spend": g["Revenue"].sum().round(2),
        }
    ).reset_index()
    return table[table["countries"] == 1].sort_values("CustomerID")


def product_month_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """(product, month) pairs in usable months with at least 1 unit sold."""
    rows = df[df["Month"].isin(usable_months(df))]
    # Total units of each product in each month it appears in.
    table = rows.groupby(["StockCode", "Month"])["Quantity"].sum().rename("units").reset_index()
    return table[table["units"] > 0].sort_values(["StockCode", "Month"])


def top_product_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """(month, k) pairs whose top k is unambiguous: more than k products sold, and no revenue
    tie between rank k and rank k + 1."""
    rows = df[df["Month"].isin(usable_months(df))]
    # Each product's revenue per month, rounded to cents so equal amounts compare equal.
    revenue = rows.groupby(["Month", "StockCode"])["Revenue"].sum().round(2).reset_index()
    records = []
    # Rank the products within each month, the same way get_top_products does, then keep each
    # k whose cut-off between rank k and k + 1 is not a tie.
    for month, group in revenue.groupby("Month"):
        ranked = group.sort_values(["Revenue", "StockCode"], ascending=[False, True])
        amounts = ranked["Revenue"].tolist()
        codes = ranked["StockCode"].tolist()
        for k in TOP_K_CHOICES:
            if len(amounts) > k and amounts[k - 1] != amounts[k]:
                records.append({"Month": month, "k": k, "products": codes[:k]})
    return pd.DataFrame(records, columns=["Month", "k", "products"])


# --- building a task set ------------------------------------------------------------------


def _pick(candidates: pd.DataFrame, n: int, seed: int, template: str) -> pd.DataFrame:
    """`n` random candidates, chosen with `seed`. Raises ValueError if there are fewer."""
    if len(candidates) < n:
        raise ValueError(f"{template}: only {len(candidates)} candidates for {n} tasks")
    return candidates.sample(n=n, random_state=seed)


def _task(name: str, template: str, i: int, prompt: dict, args: dict, reference: dict) -> Task:
    """One Task: `prompt` fills the template's question, `args` are the v1 tool calls in order,
    and the id is "<set>-<template>-<number>", such as "final-invoice_total-07"."""
    return Task(
        task_id=f"{name}-{template}-{i:02d}",
        template=template,
        prompt=PROMPTS[template].format(**prompt),
        args=args,
        reference=reference,
        grader=GRADERS[template],
    )


def build_tasks(
    df: pd.DataFrame, name: str, n_per_template: int, seed: int, pools: Pools
) -> list[Task]:
    """Build `n_per_template` tasks for each template from the values in `pools`.

    No invoice, customer or product is used twice within the set, and no (month, k) pair
    repeats. Raises ValueError if a template has too few candidates.
    """
    # Keep only the candidates in this set's pools.
    invoices = invoice_candidates(df)
    invoices = invoices[invoices["InvoiceNo"].isin(pools.invoices)]
    customers = customer_candidates(df)
    customers = customers[customers["CustomerID"].isin(pools.customers)]
    # Values already taken, so the next templates do not reuse them.
    used_invoices: set[str] = set()
    used_customers: set[str] = set()
    tasks: list[Task] = []

    # invoice_customer first: it needs an invoice AND its customer, the scarcest combination.
    # The merge keeps invoices whose customer is a single-country candidate in this pool.
    linked = invoices.merge(customers, left_on="customer", right_on="CustomerID")
    for i, row in enumerate(
        _pick(linked, n_per_template, seed, "invoice_customer").itertuples(), 1
    ):
        used_invoices.add(row.InvoiceNo)
        used_customers.add(row.CustomerID)
        tasks.append(
            _task(
                name,
                "invoice_customer",
                i,
                {"invoice": row.InvoiceNo},
                {
                    "get_invoice": {"invoice_no": row.InvoiceNo},
                    "get_customer_orders": {"customer_id": row.CustomerID},
                },
                {"country": str(row.country), "total_spend": float(row.total_spend)},
            )
        )

    # invoice_total: any invoice invoice_customer did not take.
    free = invoices[~invoices["InvoiceNo"].isin(used_invoices)]
    for i, row in enumerate(_pick(free, n_per_template, seed, "invoice_total").itertuples(), 1):
        tasks.append(
            _task(
                name,
                "invoice_total",
                i,
                {"invoice": row.InvoiceNo},
                {"get_invoice": {"invoice_no": row.InvoiceNo}},
                {"total_revenue": float(row.total_revenue)},
            )
        )

    # customer_orders: any customer invoice_customer did not take.
    free = customers[~customers["CustomerID"].isin(used_customers)]
    for i, row in enumerate(_pick(free, n_per_template, seed, "customer_orders").itertuples(), 1):
        tasks.append(
            _task(
                name,
                "customer_orders",
                i,
                {"customer": row.CustomerID},
                {"get_customer_orders": {"customer_id": row.CustomerID}},
                {"invoices": int(row.invoices), "total_spend": float(row.total_spend)},
            )
        )

    # product_units: one random month per product, so no product appears twice. Its month need
    # not be in the set's month pool: only top_products months are kept apart.
    pairs = product_month_candidates(df)
    pairs = pairs[pairs["StockCode"].isin(pools.products)]
    pairs = pairs.sample(frac=1, random_state=seed).drop_duplicates("StockCode")  # 1 per product
    for i, row in enumerate(_pick(pairs, n_per_template, seed, "product_units").itertuples(), 1):
        tasks.append(
            _task(
                name,
                "product_units",
                i,
                {"product": row.StockCode, "month": row.Month},
                {"get_product_sales": {"stock_code": row.StockCode, "month": row.Month}},
                {"units_sold": int(row.units)},
            )
        )

    # top_products: (month, k) pairs from this set's months; a month may come back with another k.
    tops = top_product_candidates(df)
    tops = tops[tops["Month"].isin(pools.months)]
    for i, row in enumerate(_pick(tops, n_per_template, seed, "top_products").itertuples(), 1):
        tasks.append(
            _task(
                name,
                "top_products",
                i,
                {"k": row.k, "month": row.Month},
                {"get_top_products": {"month": row.Month, "k": int(row.k)}},
                {"products": [str(code) for code in row.products]},
            )
        )

    # Sort by template (in TEMPLATES order), then by id, so the file order is stable.
    order = {template: n for n, template in enumerate(TEMPLATES)}
    return sorted(tasks, key=lambda t: (order[t.template], t.task_id))


def used_values(tasks: list[Task]) -> dict[str, set[str]]:
    """Every invoice, product, customer and top-products month the tasks' calls use."""
    values: dict[str, set[str]] = {pool: set() for pool in PARAMETER_POOLS.values()}
    # Walk every argument of every call and file its value under its pool.
    for task in tasks:
        for tool, args in task.args.items():
            for name, value in args.items():
                if name == "month" and tool != "get_top_products":
                    continue  # product_units months may repeat across sets
                if name in PARAMETER_POOLS:
                    values[PARAMETER_POOLS[name]].add(str(value))
    return values


def shared_values(a: list[Task], b: list[Task]) -> dict[str, set[str]]:
    """Values used by both task sets, by pool. Empty sets everywhere means no leak."""
    used_a, used_b = used_values(a), used_values(b)
    return {pool: used_a[pool] & used_b[pool] for pool in used_a}


def to_jsonl(tasks: list[Task]) -> str:
    """The tasks as JSONL text, one record per line (the format load_tasks reads)."""
    return "".join(task.model_dump_json() + "\n" for task in tasks)
