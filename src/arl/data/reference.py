"""The reference solver: answers each task by calling the query functions, with no LLM.

It works the way a perfect agent would: it makes the task's tool calls and reads the answer off
the tool results, following the chain for two-step tasks (the customer comes from the invoice,
not from the task). Its answers must equal the references that arl.data.task_builder computed
with separate pandas code, so a mismatch means a bug in a template or a query function, found
before any model runs.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from arl.data import queries
from arl.data.tasks import Task


def solve(task: Task, df: pd.DataFrame) -> dict[str, Any]:
    """The answer to `task`, in the shape of its reference, read off the query results.

    Raises LookupError if a call finds nothing, and ValueError for an invoice with no customer
    or an unknown template.
    """
    args = task.args
    # One branch per template: make the same calls an agent would, keep only the answer fields.
    if task.template == "invoice_total":
        invoice = queries.get_invoice(df, **args["get_invoice"])
        return {"total_revenue": invoice["total_revenue"]}
    if task.template == "product_units":
        sales = queries.get_product_sales(df, **args["get_product_sales"])
        return {"units_sold": sales["units_sold"]}
    if task.template == "top_products":
        top = queries.get_top_products(df, **args["get_top_products"])
        return {"products": [p["product"] for p in top["products"]]}
    if task.template == "customer_orders":
        orders = queries.get_customer_orders(df, **args["get_customer_orders"])
        return {"invoices": orders["invoices"], "total_spend": orders["total_spend"]}
    if task.template == "invoice_customer":
        # Two steps: the customer is read off the invoice result, never taken from task.args,
        # so a wrong second-call argument in a task is caught by check() below.
        invoice = queries.get_invoice(df, **args["get_invoice"])
        if invoice["customer"] is None:
            raise ValueError(f"{task.task_id}: invoice has no customer")
        orders = queries.get_customer_orders(df, invoice["customer"])
        return {"country": orders["country"], "total_spend": orders["total_spend"]}
    raise ValueError(f"{task.task_id}: unknown template {task.template!r}")


def _same(a: Any, b: Any) -> bool:
    """True if two answer values agree: floats within 0.001 (money sums can differ in the last
    bits), everything else exactly. A float never equals a non-number."""
    if isinstance(a, float) or isinstance(b, float):
        return (
            isinstance(a, int | float)
            and isinstance(b, int | float)
            and math.isclose(a, b, abs_tol=0.001)
        )
    return a == b


def check(tasks: list[Task], df: pd.DataFrame) -> list[str]:
    """Every way the reference solver disagrees with the tasks. An empty list means all agree.

    Also checks that a two-step task's second call uses the customer the first call returns.
    """
    problems = []
    for task in tasks:
        # A task the solver cannot even answer is a problem; the rest of the checks are skipped.
        try:
            answer = solve(task, df)
        except (LookupError, ValueError) as err:
            problems.append(f"{task.task_id}: {err}")
            continue
        # Same fields, and each value the same (floats with a small tolerance).
        if answer.keys() != task.reference.keys() or not all(
            _same(answer[key], task.reference[key]) for key in answer
        ):
            problems.append(f"{task.task_id}: solver {answer} != reference {task.reference}")
        if task.template == "invoice_customer":
            customer = queries.get_invoice(df, **task.args["get_invoice"])["customer"]
            if task.args["get_customer_orders"] != {"customer_id": customer}:
                problems.append(f"{task.task_id}: second call is not the invoice's customer")
    return problems
