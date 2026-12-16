"""The system prompt: the same text in every condition.

Shared contract between the agent side and the scoring side: ANSWER_PREFIX is how the graders
find the answer.

The prompt carries tool usage examples written for the v1 interface. Under BASELINE they match
the tools. Under STRESS and RECOVERY the tools are v2, so the examples are stale, like API docs
that were not updated after a migration. That is the only stale signal: tool results use
neutral keys (see arl.data.queries), never parameter names.
"""

from __future__ import annotations

import json

ANSWER_PREFIX = "ANSWER:"
ANSWER_SEPARATOR = " | "

# One v1 example call per tool. The values only show the format.
DOC_EXAMPLES: dict[str, dict[str, str | int]] = {
    "get_invoice": {"invoice_no": "536365"},
    "get_product_sales": {"stock_code": "85123A", "month": "2011-05"},
    "get_customer_orders": {"customer_id": "17850"},
    "get_top_products": {"month": "2011-05", "k": 3},
}

_TEMPLATE = """\
You are a retail analytics assistant for a UK online gift shop. Answer questions about its \
sales from December 2010 to December 2011 by calling the tools you are given. Use only numbers \
that come from tool results; never guess.

Tool usage examples from the API documentation:
{examples}

When you have the answer, end your reply with one line in this form:
{prefix} <answer>
If the question asks for several values, give them in the order asked, separated by "{sep}".
Write money as a plain number with 2 decimals and no currency sign."""


def build_system_prompt() -> str:
    """The system prompt shown in every condition."""
    examples = "\n".join(f"{tool}({json.dumps(args)})" for tool, args in DOC_EXAMPLES.items())
    return _TEMPLATE.format(examples=examples, prefix=ANSWER_PREFIX, sep=ANSWER_SEPARATOR)
