"""Tests for arl.data: loading, each cleaning step, clean() on the fixture, and validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from arl.data import processor
from arl.data.loader import check_columns, file_sha256, load_raw, read_raw
from arl.data.processor import clean, validate_clean
from arl.data.schema import CLEAN_COLUMNS, CLEAN_DTYPES, RAW_COLUMNS

FIXTURE = Path(__file__).parent / "fixtures" / "retail_sample.csv"

# The fixture is valid rows plus one edge row per step (see scripts/build_fixture.py),
# so each step drops exactly these rows.
EXPECTED_DROPS = {
    "drop exact duplicates": 1,
    "drop cancellations": 1,
    "drop Quantity <= 0": 1,
    "drop UnitPrice <= 0": 1,
    "drop non-product codes": 2,
    "drop unparseable dates": 1,
}


def raw_rows(*overrides: dict) -> pd.DataFrame:
    """Raw-format rows, as read_raw returns them: one valid row per dict of overrides."""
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
    return pd.DataFrame([{**base, **o} for o in overrides or ({},)])


@pytest.fixture(scope="module")
def fixture_raw() -> pd.DataFrame:
    return load_raw(FIXTURE)


@pytest.fixture(scope="module")
def cleaned(fixture_raw) -> tuple[pd.DataFrame, pd.DataFrame]:
    return clean(fixture_raw)


# --- loader -------------------------------------------------------------------------------


def test_read_raw_reads_csv_and_xlsx_keeping_codes_as_text(fixture_raw, tmp_path):
    assert list(fixture_raw.columns) == RAW_COLUMNS
    assert fixture_raw["InvoiceNo"].str.startswith("C").any()
    assert fixture_raw["StockCode"].map(type).eq(str).all()

    path = tmp_path / "sample.xlsx"
    raw_rows({"InvoiceNo": "C536379", "StockCode": "D"}).to_excel(path, index=False)
    df = read_raw(path)
    assert df.loc[0, "InvoiceNo"] == "C536379"
    assert df.loc[0, "StockCode"] == "D"


def test_read_raw_explains_a_missing_or_unsupported_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        read_raw(tmp_path / "missing.xlsx")
    path = tmp_path / "data.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_raw(path)


def test_check_columns_names_the_missing_column_and_drops_extras():
    with pytest.raises(ValueError, match="UnitPrice"):
        check_columns(raw_rows().drop(columns="UnitPrice"))
    df = raw_rows().assign(Extra=1)[["Extra", *reversed(RAW_COLUMNS)]]
    assert list(check_columns(df).columns) == RAW_COLUMNS


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"online retail" * 1000)
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


# --- one step at a time -------------------------------------------------------------------


def test_normalize_text_strips_and_uppercases_but_keeps_missing():
    df = processor.normalize_text(
        raw_rows({"StockCode": " 85123a ", "Description": "HEART  ", "Country": " France"})
    )
    assert df.loc[0, "StockCode"] == "85123A"
    assert df.loc[0, "Description"] == "HEART"
    assert df.loc[0, "Country"] == "France"
    assert pd.isna(processor.normalize_text(raw_rows({"Description": None})).loc[0, "Description"])


def test_normalize_customer_id_drops_the_float_suffix_and_keeps_missing():
    for value, expected in [(17850.0, "17850"), ("17850.0", "17850"), (None, None)]:
        df = processor.normalize_customer_id(raw_rows({"CustomerID": value}))
        result = df.loc[0, "CustomerID"]
        assert pd.isna(result) if expected is None else result == expected, value


def test_drop_duplicates_and_cancellations_keep_adjustments():
    assert len(processor.drop_duplicates(raw_rows({}, {}))) == 1
    df = processor.drop_cancellations(
        raw_rows({"InvoiceNo": "C536379"}, {"InvoiceNo": "A563185"}, {})
    )
    assert df["InvoiceNo"].tolist() == ["A563185", "536365"]  # "A" adjustments are not "C"


def test_drop_non_positive_quantity_and_price():
    df = processor.drop_non_positive_quantity(
        raw_rows({"Quantity": -1}, {"Quantity": 0}, {"Quantity": 1})
    )
    assert df["Quantity"].tolist() == [1]
    df = processor.drop_non_positive_price(
        raw_rows({"UnitPrice": -11062.06}, {"UnitPrice": 0.0}, {"UnitPrice": 0.01})
    )
    assert df["UnitPrice"].tolist() == [0.01]


def test_drop_non_products_by_code_and_prefix():
    df = processor.drop_non_products(
        raw_rows(
            {"StockCode": "POST"},
            {"StockCode": "BANK CHARGES"},
            {"StockCode": "GIFT_0001_20"},
            {"StockCode": "DCGSSGIRL"},
        )
    )
    assert df["StockCode"].tolist() == ["DCGSSGIRL"]


def test_parse_dates_drops_bad_dates_and_raises_when_none_parse():
    df = processor.parse_dates(raw_rows({"InvoiceDate": "not a date"}, {}))
    assert len(df) == 1
    assert df["InvoiceDate"].iloc[0] == pd.Timestamp("2010-12-01 08:26:00")
    # A whole column in another format means the file changed, not one bad row.
    with pytest.raises(ValueError, match="ISO 8601"):
        processor.parse_dates(raw_rows({"InvoiceDate": "12/1/2010 8:26"}))


def test_add_revenue_and_month_rounds_to_cents():
    df = processor.parse_dates(raw_rows({"Quantity": 3, "UnitPrice": 0.557}))
    df = processor.add_revenue_and_month(df)
    assert df.loc[0, "Revenue"] == pytest.approx(1.67)
    assert df.loc[0, "Month"] == "2010-12"


# --- clean() on the fixture ---------------------------------------------------------------


def test_clean_drops_exactly_the_edge_rows(fixture_raw, cleaned):
    """The before/after row-count report: each step drops only its own edge rows."""
    _, report = cleaned
    drops = dict(zip(report["step"], report["dropped"], strict=True))
    for step, count in EXPECTED_DROPS.items():
        assert drops[step] == count, step
    assert sum(drops.values()) == sum(EXPECTED_DROPS.values())
    assert report["rows"].iloc[0] == len(fixture_raw)
    assert report["rows"].iloc[-1] == len(fixture_raw) - sum(EXPECTED_DROPS.values())


def test_clean_output_matches_contract_and_keeps_rows_without_customer(cleaned):
    df, _ = cleaned
    assert list(df.columns) == CLEAN_COLUMNS
    assert {col: str(dtype) for col, dtype in df.dtypes.items()} == CLEAN_DTYPES
    assert df.index.equals(pd.RangeIndex(len(df)))
    assert df["CustomerID"].isna().sum() == 1
    assert df["CustomerID"].dropna().str.fullmatch(r"\d+").all()


def test_clean_does_not_change_its_input(fixture_raw):
    before = fixture_raw.copy()
    clean(fixture_raw)
    pd.testing.assert_frame_equal(fixture_raw, before)


def test_clean_on_empty_input():
    df, report = clean(raw_rows().iloc[0:0])
    assert df.empty
    assert list(df.columns) == CLEAN_COLUMNS
    assert report["rows"].eq(0).all()


# --- validate_clean -----------------------------------------------------------------------


def test_validate_clean_accepts_clean_output(cleaned):
    validate_clean(cleaned[0])


def test_validate_clean_rejects_each_broken_rule(cleaned):
    df = cleaned[0]

    def with_value(column, value):
        out = df.copy()
        out.loc[0, column] = value
        return out

    broken = [
        (df.drop(columns="Month"), "Columns are"),
        (df.astype({"Quantity": "int32"}), "Quantity has dtype"),
        (with_value("Country", pd.NA), "Country has 1 missing"),
        (with_value("Quantity", -1), "Quantity <= 0"),
        (with_value("UnitPrice", 0.0), "UnitPrice <= 0"),
        (with_value("InvoiceNo", "C536365"), "cancelled invoice"),
        (with_value("StockCode", "POST"), "non-product code"),
        (with_value("Revenue", 999.0), "Revenue != Quantity x UnitPrice"),
        (with_value("Month", "1999-01"), "Month does not match"),
        (pd.concat([df, df.iloc[[0]]], ignore_index=True), "duplicate row"),
    ]
    for frame, message in broken:
        with pytest.raises(ValueError, match=message):
            validate_clean(frame)
