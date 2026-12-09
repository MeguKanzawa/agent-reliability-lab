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


def test_read_raw_csv_keeps_codes_as_text(fixture_raw):
    assert list(fixture_raw.columns) == RAW_COLUMNS
    assert fixture_raw["InvoiceNo"].str.startswith("C").any()
    assert fixture_raw["StockCode"].map(type).eq(str).all()


def test_read_raw_xlsx(tmp_path):
    path = tmp_path / "sample.xlsx"
    raw_rows({"InvoiceNo": "C536379", "StockCode": "D"}).to_excel(path, index=False)
    df = read_raw(path)
    assert df.loc[0, "InvoiceNo"] == "C536379"
    assert df.loc[0, "StockCode"] == "D"


def test_read_raw_missing_file_points_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        read_raw(tmp_path / "missing.xlsx")


def test_read_raw_rejects_other_file_types(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_raw(path)


def test_check_columns_names_the_missing_column():
    with pytest.raises(ValueError, match="UnitPrice"):
        check_columns(raw_rows().drop(columns="UnitPrice"))


def test_check_columns_drops_extra_columns_and_orders():
    df = raw_rows().assign(Extra=1)[["Extra", *reversed(RAW_COLUMNS)]]
    assert list(check_columns(df).columns) == RAW_COLUMNS


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"online retail" * 1000)
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


# --- one step at a time -------------------------------------------------------------------


def test_normalize_text_strips_and_uppercases():
    df = processor.normalize_text(
        raw_rows({"StockCode": " 85123a ", "Description": "HEART  ", "Country": " France"})
    )
    assert df.loc[0, "StockCode"] == "85123A"
    assert df.loc[0, "Description"] == "HEART"
    assert df.loc[0, "Country"] == "France"


def test_normalize_text_keeps_missing_description():
    df = processor.normalize_text(raw_rows({"Description": None}))
    assert pd.isna(df.loc[0, "Description"])


@pytest.mark.parametrize(
    ("value", "expected"), [(17850.0, "17850"), ("17850.0", "17850"), (None, None)]
)
def test_normalize_customer_id(value, expected):
    result = processor.normalize_customer_id(raw_rows({"CustomerID": value})).loc[0, "CustomerID"]
    assert pd.isna(result) if expected is None else result == expected


def test_drop_duplicates_keeps_one_copy():
    assert len(processor.drop_duplicates(raw_rows({}, {}))) == 1


def test_drop_cancellations_keeps_adjustments():
    df = processor.drop_cancellations(
        raw_rows({"InvoiceNo": "C536379"}, {"InvoiceNo": "A563185"}, {})
    )
    assert df["InvoiceNo"].tolist() == ["A563185", "536365"]


def test_drop_non_positive_quantity():
    df = processor.drop_non_positive_quantity(
        raw_rows({"Quantity": -1}, {"Quantity": 0}, {"Quantity": 1})
    )
    assert df["Quantity"].tolist() == [1]


def test_drop_non_positive_price():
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


def test_parse_dates_drops_bad_dates():
    df = processor.parse_dates(raw_rows({"InvoiceDate": "not a date"}, {}))
    assert len(df) == 1
    assert df["InvoiceDate"].iloc[0] == pd.Timestamp("2010-12-01 08:26:00")


def test_parse_dates_raises_when_no_date_parses():
    with pytest.raises(ValueError, match="ISO 8601"):
        processor.parse_dates(raw_rows({"InvoiceDate": "12/1/2010 8:26"}))


def test_add_revenue_and_month_rounds_to_cents():
    df = processor.parse_dates(raw_rows({"Quantity": 3, "UnitPrice": 0.557}))
    df = processor.add_revenue_and_month(df)
    assert df.loc[0, "Revenue"] == pytest.approx(1.67)
    assert df.loc[0, "Month"] == "2010-12"


# --- clean() on the fixture ---------------------------------------------------------------


def test_clean_drops_exactly_the_edge_rows(fixture_raw, cleaned):
    _, report = cleaned
    drops = dict(zip(report["step"], report["dropped"], strict=True))
    for step, count in EXPECTED_DROPS.items():
        assert drops[step] == count, step
    assert sum(drops.values()) == sum(EXPECTED_DROPS.values())
    assert report["rows"].iloc[0] == len(fixture_raw)
    assert report["rows"].iloc[-1] == len(fixture_raw) - sum(EXPECTED_DROPS.values())


def test_clean_output_matches_contract(cleaned):
    df, _ = cleaned
    assert list(df.columns) == CLEAN_COLUMNS
    assert {col: str(dtype) for col, dtype in df.dtypes.items()} == CLEAN_DTYPES
    assert df.index.equals(pd.RangeIndex(len(df)))


def test_clean_keeps_rows_without_customer(cleaned):
    df, _ = cleaned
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


def test_validate_clean_rejects_wrong_columns(cleaned):
    with pytest.raises(ValueError, match="Columns are"):
        validate_clean(cleaned[0].drop(columns="Month"))


def test_validate_clean_rejects_wrong_dtype(cleaned):
    with pytest.raises(ValueError, match="Quantity has dtype"):
        validate_clean(cleaned[0].astype({"Quantity": "int32"}))


def test_validate_clean_rejects_missing_values(cleaned):
    df = cleaned[0].copy()
    df.loc[0, "Country"] = pd.NA
    with pytest.raises(ValueError, match="Country has 1 missing"):
        validate_clean(df)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("Quantity", -1, "Quantity <= 0"),
        ("UnitPrice", 0.0, "UnitPrice <= 0"),
        ("InvoiceNo", "C536365", "cancelled invoice"),
        ("StockCode", "POST", "non-product code"),
        ("Revenue", 999.0, "Revenue != Quantity x UnitPrice"),
        ("Month", "1999-01", "Month does not match"),
    ],
)
def test_validate_clean_rejects_bad_values(cleaned, column, value, message):
    df = cleaned[0].copy()
    df.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_clean(df)


def test_validate_clean_rejects_duplicates(cleaned):
    df = cleaned[0]
    with pytest.raises(ValueError, match="duplicate row"):
        validate_clean(pd.concat([df, df.iloc[[0]]], ignore_index=True))
