"""Read the raw UCI file and check its columns.

Reading and checking are separate functions, so tests can run on the small CSV fixture and
never need the 23 MB .xlsx file.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

from arl.data.schema import RAW_COLUMNS, RAW_FILENAME, RAW_READ_DTYPES

logger = logging.getLogger(__name__)

# src/arl/data/loader.py -> parents[3] is the repo root, so paths work from any working dir.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Where scripts/download_data.py puts the raw file (gitignored).
RAW_PATH = PROJECT_ROOT / "data" / "raw" / RAW_FILENAME


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw data from an .xlsx or .csv file, keeping invoice and stock codes as text.

    Raises FileNotFoundError (with the download command) when the file is missing, and
    ValueError for any other file type. The columns are not checked here: see check_columns.
    """
    path = Path(path)
    # Fail early with the fix in the message: the raw file is downloaded, not committed.
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: uv run python scripts/download_data.py")
    # The real data is .xlsx; tests use a small .csv fixture with the same columns.
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        df = pd.read_excel(path, dtype=RAW_READ_DTYPES)
    elif suffix == ".csv":
        df = pd.read_csv(path, dtype=RAW_READ_DTYPES)
    else:
        raise ValueError(f"Unsupported file type {suffix!r}: expected .xlsx or .csv")
    logger.info("Read %d rows from %s", len(df), path.name)
    return df


def check_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return the 8 raw columns in order, or raise if any is missing. Extra columns are dropped."""
    # A missing column means the wrong file or a changed source: stop rather than guess.
    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing required columns: {missing}")
    # Extra columns are harmless, so they are only logged and dropped.
    extra = [col for col in df.columns if col not in RAW_COLUMNS]
    if extra:
        logger.warning("Dropping unexpected columns: %s", extra)
    return df[RAW_COLUMNS]


def load_raw(path: str | Path = RAW_PATH) -> pd.DataFrame:
    """Read the raw file and check its columns."""
    return check_columns(read_raw(path))


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        # Read in chunks so a large file never has to fit in memory at once.
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
