"""Build tests/fixtures/retail_sample.csv from the raw UCI file.

    uv run python scripts/build_fixture.py

The fixture holds every valid line of a few randomly chosen invoices (at least 200 rows), so
invoice totals and customer histories can be tested, plus one row for each edge case that a
cleaning step must remove or keep. Every sampled row is valid, so the edge rows are the only
rows any step drops: tests/test_data.py relies on that. Uses a fixed seed, so re-running gives
the same file.
"""

from __future__ import annotations

import sys

import pandas as pd

from arl.data.loader import PROJECT_ROOT, RAW_PATH, load_raw
from arl.data.schema import CANCELLATION_PREFIX, NON_PRODUCT_CODES, NON_PRODUCT_PREFIXES

FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "retail_sample.csv"
SEED = 7
MIN_ROWS = 200
MAX_INVOICE_LINES = 20


def valid_mask(raw: pd.DataFrame) -> pd.Series:
    """Rows that survive every cleaning step and repeat no other row."""
    codes = raw["StockCode"].str.strip().str.upper()
    return (
        ~raw["InvoiceNo"].str.startswith(CANCELLATION_PREFIX)
        & (raw["Quantity"] > 0)
        & (raw["UnitPrice"] > 0)
        & ~codes.isin(NON_PRODUCT_CODES)
        & ~codes.str.startswith(NON_PRODUCT_PREFIXES)
        & ~raw.duplicated(keep=False)
    )


def build(raw: pd.DataFrame) -> pd.DataFrame:
    valid = raw[valid_mask(raw)]

    # Whole invoices of 2-20 lines, drawn in a fixed random order until there are enough rows.
    sizes = valid.groupby("InvoiceNo").size()
    small = sizes[sizes.between(2, MAX_INVOICE_LINES)].index.to_series()
    invoices = small.sample(frac=1, random_state=SEED)
    chosen, total = [], 0
    for invoice in invoices:
        chosen.append(invoice)
        total += sizes[invoice]
        if total >= MIN_ROWS:
            break
    sample = valid[valid["InvoiceNo"].isin(chosen)]
    rest = valid[~valid["InvoiceNo"].isin(chosen)]

    def one(rows: pd.DataFrame) -> pd.DataFrame:
        return rows.sample(1, random_state=SEED)

    codes = raw["StockCode"].str.strip().str.upper()
    first = sample.iloc[[0]]
    bad_date = sample.iloc[[1]].astype({"InvoiceDate": "string"})
    bad_date["InvoiceDate"] = "not a date"
    edge_rows = [
        first,  # exact duplicate: dropped
        one(raw[raw["InvoiceNo"].str.startswith(CANCELLATION_PREFIX)]),  # cancellation
        one(raw[~raw["InvoiceNo"].str.startswith(CANCELLATION_PREFIX) & (raw["Quantity"] < 0)]),
        one(raw[(raw["Quantity"] > 0) & (raw["UnitPrice"] == 0)]),  # free item
        one(raw[(codes == "POST") & (raw["Quantity"] > 0) & (raw["UnitPrice"] > 0)]),
        one(raw[codes.str.startswith("GIFT_") & (raw["Quantity"] > 0) & (raw["UnitPrice"] > 0)]),
        bad_date,  # unparseable date: dropped
        one(rest[rest["CustomerID"].isna()]),  # missing CustomerID: kept
    ]
    return pd.concat([sample, *edge_rows], ignore_index=True)


def main() -> int:
    fixture = build(load_raw(RAW_PATH))
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fixture.to_csv(FIXTURE_PATH, index=False)
    print(f"Wrote {len(fixture)} rows to {FIXTURE_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
