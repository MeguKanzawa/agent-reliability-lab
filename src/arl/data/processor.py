"""Clean the raw UCI Online Retail data, one logged step at a time.

Each step is a small function that takes a DataFrame and returns a new one, so each can be
tested alone. `clean()` runs them in order (STEPS) and returns the cleaned data plus a
row-count report; scripts/clean_data.py saves that report as results/final/cleaning_report.csv.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import pandas as pd

from arl.data.schema import (
    CANCELLATION_PREFIX,
    CLEAN_COLUMNS,
    CLEAN_DTYPES,
    NON_PRODUCT_CODES,
    NON_PRODUCT_PREFIXES,
    NULLABLE_COLUMNS,
    TEXT_COLUMNS,
)

logger = logging.getLogger(__name__)

# A cleaning step: takes the data and returns a new DataFrame, never changing its input.
Step = Callable[[pd.DataFrame], pd.DataFrame]


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from text columns and uppercase stock codes."""
    out = df.copy()
    # Stray spaces would make "85123A " and "85123A" look like two products.
    for col in TEXT_COLUMNS:
        out[col] = out[col].astype("string").str.strip()
    # Stock codes appear in mixed case ("85123a"); uppercase makes each product one code.
    out["StockCode"] = out["StockCode"].str.upper()
    return out


def normalize_customer_id(df: pd.DataFrame) -> pd.DataFrame:
    """Turn CustomerID 17850.0 (or "17850.0") into the string "17850"; missing stays <NA>."""
    out = df.copy()
    # Excel stores the ID as a float. Going through nullable Int64 drops the ".0" and keeps
    # missing IDs as <NA> instead of turning them into the text "nan".
    ids = pd.to_numeric(out["CustomerID"], errors="coerce")
    out["CustomerID"] = ids.astype("Int64").astype("string")
    return out


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that repeat another row exactly (the first copy is kept).

    Runs after the text and ID normalization, so rows that differ only in spacing or in
    "17850" against "17850.0" count as duplicates too.
    """
    return df.drop_duplicates()


def drop_cancellations(df: pd.DataFrame) -> pd.DataFrame:
    """Drop cancelled invoices, whose numbers start with "C"."""
    return df[~df["InvoiceNo"].str.startswith(CANCELLATION_PREFIX)]


def drop_non_positive_quantity(df: pd.DataFrame) -> pd.DataFrame:
    """Drop returns and stock adjustments (Quantity <= 0)."""
    return df[df["Quantity"] > 0]


def drop_non_positive_price(df: pd.DataFrame) -> pd.DataFrame:
    """Drop free items and bad-debt adjustments (UnitPrice <= 0)."""
    return df[df["UnitPrice"] > 0]


def drop_non_products(df: pd.DataFrame) -> pd.DataFrame:
    """Drop postage, fees and gift vouchers, which are not products."""
    codes = df["StockCode"]
    # A row is a fee if its code is a known non-product code or starts with "GIFT_".
    is_fee = codes.isin(NON_PRODUCT_CODES) | codes.str.startswith(NON_PRODUCT_PREFIXES)
    return df[~is_fee]


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse InvoiceDate (ISO 8601, as the .xlsx and the fixture store it) and drop bad dates.

    Raises if no date parses at all: that means a different date format, not bad rows, and
    dropping every row silently would hide it.
    """
    out = df.copy()
    # errors="coerce" turns an unparseable date into NaT, so bad rows can be dropped below.
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], format="ISO8601", errors="coerce")
    parsed = out["InvoiceDate"].notna()
    if len(out) and not parsed.any():
        raise ValueError("No InvoiceDate could be parsed as ISO 8601; check the date format")
    return out[parsed]


def add_revenue_and_month(df: pd.DataFrame) -> pd.DataFrame:
    """Add Revenue (Quantity x UnitPrice, 2 decimals) and Month ("YYYY-MM")."""
    out = df.copy()
    # Rounded to cents per line, so sums match what an invoice would show.
    out["Revenue"] = (out["Quantity"] * out["UnitPrice"]).round(2)
    # Year and month together, so Dec 2010 and Dec 2011 are separate months.
    out["Month"] = out["InvoiceDate"].dt.strftime("%Y-%m")
    return out


def enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Put the columns in contract order with contract dtypes, and renumber the index.

    Runs last, after Revenue and Month exist; reset_index removes the gaps the dropped rows
    left, so row positions are 0..n-1.
    """
    return df[CLEAN_COLUMNS].astype(CLEAN_DTYPES).reset_index(drop=True)


# The cleaning steps, in the order they run, with the name each gets in the report. The order
# matters: text and IDs are normalized before duplicates are found, and dates are parsed
# before Month is derived from them. Steps that only reshape values (no rows dropped) are
# listed too, so the report shows 0 for them.
STEPS: list[tuple[str, Step]] = [
    ("normalize text", normalize_text),
    ("normalize CustomerID", normalize_customer_id),
    ("drop exact duplicates", drop_duplicates),
    ("drop cancellations", drop_cancellations),
    ("drop Quantity <= 0", drop_non_positive_quantity),
    ("drop UnitPrice <= 0", drop_non_positive_price),
    ("drop non-product codes", drop_non_products),
    ("drop unparseable dates", parse_dates),
    ("add Revenue and Month", add_revenue_and_month),
    ("enforce schema", enforce_schema),
]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every cleaning step in order.

    Returns the cleaned DataFrame and a report with one row per step: the step name, the rows
    left after it and the rows it dropped. The first report row is the raw input.
    """
    df = raw
    rows = [{"step": "raw", "rows": len(df), "dropped": 0}]
    # Run each step and record how many rows it removed, for the cleaning report.
    for name, step in STEPS:
        before = len(df)
        df = step(df)
        dropped = before - len(df)
        logger.info("%-24s %8d rows (-%d)", name, len(df), dropped)
        rows.append({"step": name, "rows": len(df), "dropped": dropped})
    # Check the result against the contract, so a bad step fails here and not in a query.
    validate_clean(df)
    return df, pd.DataFrame(rows)


def validate_clean(df: pd.DataFrame) -> None:
    """Raise ValueError listing every way `df` breaks the clean-data contract.

    Problems are collected and reported together, so one run shows everything that is wrong.
    """
    # Structure first: exact column names and order.
    if list(df.columns) != CLEAN_COLUMNS:
        raise ValueError(f"Columns are {list(df.columns)}, expected {CLEAN_COLUMNS}")
    problems = []
    # Then types and missing values.
    for col, dtype in CLEAN_DTYPES.items():
        if str(df[col].dtype) != dtype:
            problems.append(f"{col} has dtype {df[col].dtype}, expected {dtype}")
    for col in CLEAN_COLUMNS:
        if col not in NULLABLE_COLUMNS and df[col].isna().any():
            problems.append(f"{col} has {int(df[col].isna().sum())} missing values")
    if problems:  # the value checks below assume the right dtypes and no nulls
        raise ValueError("Clean data breaks the schema: " + "; ".join(problems))

    # Then the values: each check is a boolean mask that is True for a row breaking that rule.
    # Revenue allows half a cent of slack for the rounding in add_revenue_and_month.
    checks = {
        "Quantity <= 0": df["Quantity"] <= 0,
        "UnitPrice <= 0": df["UnitPrice"] <= 0,
        "cancelled invoice": df["InvoiceNo"].str.startswith(CANCELLATION_PREFIX),
        "non-product code": df["StockCode"].isin(NON_PRODUCT_CODES)
        | df["StockCode"].str.startswith(NON_PRODUCT_PREFIXES),
        "Revenue != Quantity x UnitPrice": (df["Revenue"] - df["Quantity"] * df["UnitPrice"]).abs()
        > 0.0051,
        "Month does not match InvoiceDate": df["Month"] != df["InvoiceDate"].dt.strftime("%Y-%m"),
        "duplicate row": df.duplicated(),
    }
    for name, bad in checks.items():
        if bad.any():
            problems.append(f"{int(bad.sum())} rows with {name}")
    if problems:
        raise ValueError("Clean data breaks the schema: " + "; ".join(problems))
