"""Download the UCI Online Retail file into data/raw/ and check its SHA-256.

    uv run python scripts/download_data.py

Does nothing if the file is already there and its hash matches.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

from arl.data.loader import RAW_PATH, file_sha256
from arl.data.schema import DATASET_SHA256, DATASET_URL, RAW_FILENAME


def download(url: str, target: Path) -> None:
    """Download the zip at `url` and extract only RAW_FILENAME to `target`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # The zip goes to a temporary folder that is deleted afterwards; only the .xlsx is kept.
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "online_retail.zip"
        print(f"Downloading {url} ...")
        with urlopen(url, timeout=60) as response, zip_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        with zipfile.ZipFile(zip_path) as archive:
            if RAW_FILENAME not in archive.namelist():
                raise RuntimeError(f"{RAW_FILENAME} not in the zip: {archive.namelist()}")
            # Copy the one member needed instead of extractall, so no other path is written.
            with archive.open(RAW_FILENAME) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def main() -> int:
    """Download and verify the raw file. Returns the exit code: 0 on success, 1 on a bad hash."""
    # Already downloaded: check it, but never overwrite a file that may have been edited.
    if RAW_PATH.is_file():
        if file_sha256(RAW_PATH) == DATASET_SHA256:
            print(f"{RAW_PATH} is already present and its hash matches.")
            return 0
        print(
            f"{RAW_PATH} exists but its SHA-256 does not match. Delete it and run this again.",
            file=sys.stderr,
        )
        return 1

    download(DATASET_URL, RAW_PATH)
    actual = file_sha256(RAW_PATH)
    # A wrong hash means a changed or broken download: delete it so it is never used.
    if actual != DATASET_SHA256:
        RAW_PATH.unlink()
        print(f"Downloaded file has SHA-256 {actual}, expected {DATASET_SHA256}.", file=sys.stderr)
        return 1
    print(f"Saved {RAW_PATH} and verified its SHA-256.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
