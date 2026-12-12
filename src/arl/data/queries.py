"""The 4 tool behaviours, as plain pandas functions on the clean DataFrame.

Day-1 contract (Person A -> Person B). The signatures and result shapes below are fixed; the
bodies are Person A's to write. Person B's ToolRegistry calls them with the v1 parameter names
(arl.agents.tools maps v2 names back first).

Every function follows these rules:

- `df` is the clean DataFrame described by arl.data.schema.CLEAN_DTYPES.
- The result holds plain Python types only (str, int, float, None, list, dict), so it can be
  sent to the model as JSON. Money is rounded to 2 decimals.
- Result keys never repeat a tool parameter name (no "invoice_no", "stock_code",
  "customer_id" or "k"), so tool results give no hint about either interface version.
- An ID that matches nothing raises LookupError with a short message, such as
  "invoice 123456 not found". The registry turns that into {"error": "not_found",
  "message": ...} for the model; it is not an invalid call. Like result keys, the message
  must not name a parameter.

tests/fixtures/tool_results_sample.json holds the expected result of 8 calls on the cleaned
retail_sample.csv. tests/test_contracts.py checks these functions against it once they exist.
"""

from __future__ import annotations

from typing import TypedDict

import pandas as pd

_TODO = "Person A: implement in arl/data/queries.py (see the module docstring for the contract)"


class InvoiceLine(TypedDict):
    product: str  # StockCode
    description: str
    quantity: int
    unit_price: float
    revenue: float


class Invoice(TypedDict):
    invoice: str
    date: str  # "YYYY-MM-DD HH:MM"
    customer: str | None  # None for sales with no CustomerID
    country: str
    lines: list[InvoiceLine]  # in the order of the clean data
    total_revenue: float


class ProductSales(TypedDict):
    product: str
    description: str  # the product's most frequent description (212 products have several)
    month: str
    units_sold: int  # 0 when a known product sold nothing that month
    revenue: float


class CustomerOrders(TypedDict):
    customer: str
    country: str  # the customer's most frequent country (8 customers have several)
    invoices: int
    total_spend: float


class TopProduct(TypedDict):
    rank: int  # 1 = highest revenue
    product: str
    description: str
    revenue: float


class TopProducts(TypedDict):
    month: str
    products: list[TopProduct]  # highest revenue first; ties broken by product code


def get_invoice(df: pd.DataFrame, invoice_no: str) -> Invoice:
    """One invoice with its lines and total. Raises LookupError for an unknown invoice."""
    raise NotImplementedError(_TODO)


def get_product_sales(df: pd.DataFrame, stock_code: str, month: str) -> ProductSales:
    """Units and revenue of one product in one month. Raises LookupError for an unknown product."""
    raise NotImplementedError(_TODO)


def get_customer_orders(df: pd.DataFrame, customer_id: str) -> CustomerOrders:
    """Invoice count and total spend of one customer. Raises LookupError for an unknown customer."""
    raise NotImplementedError(_TODO)


def get_top_products(df: pd.DataFrame, month: str, k: int) -> TopProducts:
    """The k products with the highest revenue in a month. Raises LookupError for a month
    with no sales."""
    raise NotImplementedError(_TODO)
