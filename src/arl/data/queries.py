"""The 4 tool behaviours, as plain pandas functions on the clean DataFrame.

Day-1 contract. The signatures and result shapes below are fixed. 
The reference solver and task generator call them directly, so the ground truth and the
tools can never disagree.

Every function follows these rules:

- `df` is the clean DataFrame described by arl.data.schema.CLEAN_DTYPES.
- The result holds plain Python types only (str, int, float, None, list, dict), so it can be
  sent to the model as JSON. Money is rounded to 2 decimals.
- Result keys never repeat a tool parameter name (no "invoice_no", "stock_code",
  "customer_id" or "k"), so tool results give no hint about either interface version.
- An ID that matches nothing raises LookupError with a short message. The registry turns that
  into {"error": "not_found", "message": ...} for the model; it is not an invalid call.

- Where the data has several values for one thing (a product's description, a customer's
  country), the most frequent one wins, and a tie goes to the alphabetically first. Results
  therefore never depend on row order.

tests/fixtures/tool_results_sample.json holds the expected result of 8 calls on the cleaned
retail_sample.csv; tests/test_contracts.py checks these functions against it, and
tests/test_queries.py covers the edge cases.
"""

from __future__ import annotations

from typing import TypedDict

import pandas as pd

DATE_FORMAT = "%Y-%m-%d %H:%M"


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
    rows = _rows(df, "InvoiceNo", invoice_no)
    if rows.empty:
        raise LookupError(f"No invoice {invoice_no!r}")
    # Customer and country never vary within an invoice. The time does in 42 invoices, by one
    # minute; the first line is always the earliest, so "date" is when the invoice started.
    first = rows.iloc[0]
    lines: list[InvoiceLine] = [
        {
            "product": str(row.StockCode),
            "description": str(row.Description),
            "quantity": int(row.Quantity),
            "unit_price": _money(row.UnitPrice),
            "revenue": _money(row.Revenue),
        }
        for row in rows.itertuples(index=False)
    ]
    return {
        "invoice": invoice_no,
        "date": first["InvoiceDate"].strftime(DATE_FORMAT),
        "customer": None if pd.isna(first["CustomerID"]) else str(first["CustomerID"]),
        "country": str(first["Country"]),
        "lines": lines,
        "total_revenue": _money(rows["Revenue"].sum()),
    }


def get_product_sales(df: pd.DataFrame, stock_code: str, month: str) -> ProductSales:
    """Units and revenue of one product in one month. Raises LookupError for an unknown product."""
    rows = _rows(df, "StockCode", stock_code)
    if rows.empty:
        raise LookupError(f"No product {stock_code!r}")
    in_month = _rows(rows, "Month", month)
    return {
        "product": stock_code,
        "description": _most_frequent(rows["Description"]),
        "month": month,
        "units_sold": int(in_month["Quantity"].sum()),
        "revenue": _money(in_month["Revenue"].sum()),
    }


def get_customer_orders(df: pd.DataFrame, customer_id: str) -> CustomerOrders:
    """Invoice count and total spend of one customer. Raises LookupError for an unknown customer."""
    rows = _rows(df, "CustomerID", customer_id)
    if rows.empty:
        raise LookupError(f"No customer {customer_id!r}")
    return {
        "customer": customer_id,
        "country": _most_frequent(rows["Country"]),
        "invoices": int(rows["InvoiceNo"].nunique()),
        "total_spend": _money(rows["Revenue"].sum()),
    }


def get_top_products(df: pd.DataFrame, month: str, k: int) -> TopProducts:
    """The k products with the highest revenue in a month. Raises LookupError for a month
    with no sales."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    rows = _rows(df, "Month", month)
    if rows.empty:
        raise LookupError(f"No sales in month {month!r}")
    # Round before sorting, so products with the same revenue in cents tie exactly and the
    # tie-break by product code applies (float sums can differ in the 12th decimal).
    revenue = rows.groupby("StockCode")["Revenue"].sum().round(2).rename("revenue").reset_index()
    top = revenue.sort_values(["revenue", "StockCode"], ascending=[False, True]).head(k)
    codes = top["StockCode"].tolist()
    known = df[df["StockCode"].isin(codes)]
    descriptions = known.groupby("StockCode")["Description"].agg(_most_frequent)
    products: list[TopProduct] = [
        {
            "rank": rank,
            "product": str(code),
            "description": descriptions[code],
            "revenue": _money(amount),
        }
        for rank, (code, amount) in enumerate(zip(codes, top["revenue"], strict=True), start=1)
    ]
    return {"month": month, "products": products}


def _rows(df: pd.DataFrame, column: str, value: str) -> pd.DataFrame:
    """Rows where `column` equals `value`. A missing value (no CustomerID) never matches."""
    return df[df[column].eq(value).fillna(False).astype(bool)]


def _most_frequent(values: pd.Series) -> str:
    """The most common value; a tie goes to the alphabetically first."""
    counts = values.value_counts()
    return str(min(counts[counts == counts.max()].index))


def _money(amount: float) -> float:
    """A plain Python float rounded to cents, so results serialise as JSON."""
    return round(float(amount), 2)
