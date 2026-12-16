"""Edge cases for arl.data.queries. The 8 recorded results are checked in test_contracts.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from arl.agents.tools import RENAMES
from arl.data import queries
from arl.data.loader import load_raw
from arl.data.processor import clean

FIXTURE = Path(__file__).parent / "fixtures" / "retail_sample.csv"
PARAMETER_NAMES = {
    name for renames in RENAMES.values() for pair in renames.items() for name in pair
}


def clean_rows(*rows: dict) -> pd.DataFrame:
    """A clean DataFrame built from raw-format rows, each a dict of overrides on a valid row."""
    base = {
        "InvoiceNo": "536365",
        "StockCode": "85123A",
        "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
        "Quantity": 6,
        "InvoiceDate": "2010-12-01 08:26:00",
        "UnitPrice": 2.55,
        "CustomerID": 17850.0,
        "Country": "United Kingdom",
    }
    return clean(pd.DataFrame([{**base, **row} for row in rows]))[0]


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return clean(load_raw(FIXTURE))[0]


def all_keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in all_keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in all_keys(v)}
    return set()


def plain_types_only(value) -> bool:
    """True if `value` holds only the JSON types the contract allows (no numpy or pandas)."""
    if isinstance(value, dict):
        return all(isinstance(k, str) and plain_types_only(v) for k, v in value.items())
    if isinstance(value, list):
        return all(plain_types_only(v) for v in value)
    return value is None or type(value) in (str, int, float, bool)


def sample_results(df: pd.DataFrame) -> list[dict]:
    return [
        queries.get_invoice(df, "559790"),
        queries.get_product_sales(df, "22090", "2011-05"),
        queries.get_customer_orders(df, "13220"),
        queries.get_top_products(df, "2011-10", 3),
    ]


# --- rules every result follows -----------------------------------------------------------


def test_results_hold_plain_json_with_neutral_keys(df):
    """JSON-safe types only, and no key that is a tool parameter name (v1 or v2), so a result
    never hints at the interface version."""
    for result in sample_results(df):
        assert plain_types_only(result), result
        json.dumps(result)
        assert not all_keys(result) & PARAMETER_NAMES


def test_queries_do_not_change_the_dataframe(df):
    before = df.copy()
    sample_results(df)
    pd.testing.assert_frame_equal(df, before)


def test_unknown_ids_raise_lookup_error(df):
    unknown = [
        (lambda: queries.get_invoice(df, "999999"), "No invoice '999999'"),
        (lambda: queries.get_product_sales(df, "NOPE1", "2011-05"), "No product 'NOPE1'"),
        (lambda: queries.get_customer_orders(df, "99999"), "No customer '99999'"),
        (lambda: queries.get_top_products(df, "2015-01", 3), "No sales in month '2015-01'"),
    ]
    for call, message in unknown:
        with pytest.raises(LookupError, match=message):
            call()


# --- one test per query, on hand-checked numbers ------------------------------------------


def test_get_invoice_rounds_the_total_and_allows_no_customer(df):
    lines = clean_rows(
        {"StockCode": "A1", "Quantity": 3, "UnitPrice": 0.1},
        {"StockCode": "B2", "Quantity": 3, "UnitPrice": 0.2},
    )
    invoice = queries.get_invoice(lines, "536365")
    assert [line["revenue"] for line in invoice["lines"]] == [0.3, 0.6]
    assert invoice["total_revenue"] == 0.9  # not 0.8999999999999999

    invoice_no = df.loc[df["CustomerID"].isna(), "InvoiceNo"].iloc[0]
    assert queries.get_invoice(df, invoice_no)["customer"] is None


def test_get_product_sales_counts_one_month_and_picks_a_stable_description():
    df = clean_rows(
        {"Quantity": 2, "InvoiceDate": "2011-05-03 10:00:00"},
        {"InvoiceNo": "536366", "Quantity": 5, "InvoiceDate": "2011-05-30 10:00:00"},
        {"InvoiceNo": "536367", "Quantity": 7, "InvoiceDate": "2011-06-01 10:00:00"},
    )
    sales = queries.get_product_sales(df, "85123A", "2011-05")
    assert sales["units_sold"] == 7
    assert sales["revenue"] == pytest.approx(7 * 2.55)

    # The description is the most frequent one; a tie goes to the alphabetical first.
    df = clean_rows(
        {"Description": "ZEBRA MUG"},
        {"InvoiceNo": "536366", "Description": "ZEBRA MUG"},
        {"InvoiceNo": "536367", "Description": "A MUG"},
    )
    assert queries.get_product_sales(df, "85123A", "2010-12")["description"] == "ZEBRA MUG"
    tie = clean_rows({"Description": "ZEBRA MUG"}, {"InvoiceNo": "536366", "Description": "A MUG"})
    assert queries.get_product_sales(tie, "85123A", "2010-12")["description"] == "A MUG"


def test_get_customer_orders_counts_invoices_not_lines():
    df = clean_rows(
        {"StockCode": "A1"},
        {"StockCode": "B2"},
        {"InvoiceNo": "536366", "Country": "France"},
        {"InvoiceNo": "536367", "CustomerID": 12345.0},
    )
    orders = queries.get_customer_orders(df, "17850")
    assert orders["invoices"] == 2
    assert orders["total_spend"] == pytest.approx(3 * 6 * 2.55)
    assert orders["country"] == "United Kingdom"  # 2 rows of 3

    tie = clean_rows({"Country": "United Kingdom"}, {"InvoiceNo": "536366", "Country": "France"})
    assert queries.get_customer_orders(tie, "17850")["country"] == "France"  # alphabetical


def test_get_top_products_breaks_ties_by_code_and_checks_k(df):
    rows = clean_rows(
        {"StockCode": "B2", "Quantity": 1, "UnitPrice": 0.1},
        {"StockCode": "B2", "InvoiceNo": "536366", "Quantity": 1, "UnitPrice": 0.2},
        {"StockCode": "A1", "Quantity": 3, "UnitPrice": 0.1},
        {"StockCode": "C3", "Quantity": 1, "UnitPrice": 5.0},
    )
    top = queries.get_top_products(rows, "2010-12", 3)["products"]
    assert [p["product"] for p in top] == ["C3", "A1", "B2"]  # A1 and B2 both 0.30
    assert [p["rank"] for p in top] == [1, 2, 3]
    assert len(queries.get_top_products(rows, "2010-12", 10)["products"]) == 3  # fewer than k

    with pytest.raises(ValueError, match="at least 1"):
        queries.get_top_products(df, "2011-10", 0)
