"""The 4 retail tools, in two interface versions.

Shared contract between the agent side and the scoring side. Change it only in a pull request
both authors approve.

v1 is the original interface. v2 renames exactly one parameter per tool (RENAMES) and changes
nothing else: each v2 model is generated from its v1 model by renaming fields, so types,
formats, limits and descriptions stay identical. tests/test_tools.py checks that the two JSON
Schemas differ only in the renamed keys. That is the answer to "how do you know v2 means the
same as v1?".

What the model sees per condition is set in arl.experiments.perturb. In short, in the default
"stale docs" mode: the system prompt always carries the same v1 usage examples
(arl.agents.prompts), BASELINE shows and enforces v1, and STRESS and RECOVERY show and enforce v2.

The query functions behind the tools (arl.data.queries) take the v1 names, so the registry
maps v2 names back with to_canonical() before calling them.
"""

from __future__ import annotations

from functools import cache
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from arl.models.base import ToolSpec

Version = Literal["v1", "v2"]
VERSIONS: tuple[Version, ...] = ("v1", "v2")


class ToolArgs(BaseModel):
    """Base for tool arguments: unknown fields are rejected, and types are never coerced
    ("536365" is a string and 536365 is not)."""

    model_config = ConfigDict(extra="forbid", strict=True)


# Field types, shared by both versions. The descriptions say what a value is, not what the
# parameter is called, so they fit the v1 and v2 names equally well.
InvoiceNo = Annotated[
    str,
    Field(pattern=r"^[0-9]{6}$", description='Identifies the invoice: 6 digits, e.g. "536365".'),
]
StockCode = Annotated[
    str, Field(pattern=r"^[A-Z0-9]{1,12}$", description='Identifies the product, e.g. "85123A".')
]
Month = Annotated[
    str,
    Field(pattern=r"^[0-9]{4}-(0[1-9]|1[0-2])$", description='A month as YYYY-MM, e.g. "2011-05".'),
]
CustomerId = Annotated[
    str,
    Field(pattern=r"^[0-9]{5}$", description='Identifies the customer: 5 digits, e.g. "17850".'),
]
TopK = Annotated[int, Field(ge=1, le=10, description="How many products to return, from 1 to 10.")]


class GetInvoice(ToolArgs):
    """Look up one invoice: its date, customer, country, line items and total revenue."""

    invoice_no: InvoiceNo


class GetProductSales(ToolArgs):
    """Units sold and revenue for one product in one month."""

    stock_code: StockCode
    month: Month


class GetCustomerOrders(ToolArgs):
    """How many invoices one customer placed, their country and their total spend."""

    customer_id: CustomerId


class GetTopProducts(ToolArgs):
    """The products with the highest revenue in one month, best first."""

    month: Month
    k: TopK


V1: dict[str, type[ToolArgs]] = {
    "get_invoice": GetInvoice,
    "get_product_sales": GetProductSales,
    "get_customer_orders": GetCustomerOrders,
    "get_top_products": GetTopProducts,
}

# The interface change: one renamed parameter per tool, same meaning.
RENAMES: dict[str, dict[str, str]] = {
    "get_invoice": {"invoice_no": "invoice_number"},
    "get_product_sales": {"stock_code": "product_code"},
    "get_customer_orders": {"customer_id": "customer_number"},
    "get_top_products": {"k": "limit"},
}

TOOL_NAMES: tuple[str, ...] = tuple(V1)


def renamed(model: type[ToolArgs], renames: dict[str, str]) -> type[ToolArgs]:
    """A copy of `model` whose fields in `renames` get new names; everything else is kept."""
    fields: dict[str, Any] = {
        renames.get(name, name): (info.annotation, info)
        for name, info in model.model_fields.items()
    }
    return create_model(f"{model.__name__}V2", __base__=ToolArgs, __doc__=model.__doc__, **fields)


V2: dict[str, type[ToolArgs]] = {name: renamed(model, RENAMES[name]) for name, model in V1.items()}
ARGS: dict[str, dict[str, type[ToolArgs]]] = {"v1": V1, "v2": V2}


def args_model(tool: str, version: Version) -> type[ToolArgs]:
    """The Pydantic model that validates `tool`'s arguments in `version`."""
    return ARGS[version][tool]


def to_canonical(tool: str, version: Version, arguments: dict[str, Any]) -> dict[str, Any]:
    """Map validated arguments to the v1 names that the query functions take."""
    if version == "v1":
        return dict(arguments)
    back = {new: old for old, new in RENAMES[tool].items()}
    return {back.get(name, name): value for name, value in arguments.items()}


@cache
def tool_specs(version: Version) -> tuple[ToolSpec, ...]:
    """The 4 tools as the model sees them in `version`, with clean JSON Schemas."""
    return tuple(_spec(name, model) for name, model in ARGS[version].items())


def _spec(name: str, model: type[ToolArgs]) -> ToolSpec:
    schema = model.model_json_schema()
    description = schema.pop("description")
    schema.pop("title", None)
    for prop in schema["properties"].values():
        prop.pop("title", None)
    return ToolSpec(name=name, description=description, parameters=schema)
