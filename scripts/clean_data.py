"""Clean the raw UCI file and save the before/after row counts.

    uv run python scripts/clean_data.py

Prints one line per cleaning step and writes results/final/cleaning_report.csv (the report's
before/after table) and results/final/revenue_by_month.csv (the app's Data tab, so it needs no
raw data). Run download_data.py first.
"""

from __future__ import annotations

import logging
import sys

from arl.dashboard.charts import revenue_by_month
from arl.data.loader import PROJECT_ROOT, RAW_PATH, load_raw
from arl.data.processor import clean

# Both outputs are committed under results/final, so the app can show them without raw data.
REPORT_PATH = PROJECT_ROOT / "results" / "final" / "cleaning_report.csv"
REVENUE_PATH = PROJECT_ROOT / "results" / "final" / "revenue_by_month.csv"


def main() -> int:
    """Clean the raw file, save the two CSVs and print a summary. Returns the exit code."""
    # INFO level, so clean() prints its per-step row counts.
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df, report = clean(load_raw(RAW_PATH))

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT_PATH, index=False)
    revenue_by_month(df).to_csv(REVENUE_PATH, index=False)

    # Summary for the terminal: the step table, then the size of the clean data.
    print()
    print(report.to_string(index=False))
    print()
    print(
        f"{len(df):,} clean rows, {df['InvoiceNo'].nunique():,} invoices, "
        f"{df['StockCode'].nunique():,} products, {df['CustomerID'].nunique():,} customers"
    )
    print(f"{int(df['CustomerID'].isna().sum()):,} rows have no CustomerID (kept)")
    print(f"Months: {df['Month'].min()} to {df['Month'].max()}")
    for path in (REPORT_PATH, REVENUE_PATH):
        print(f"Saved {path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
