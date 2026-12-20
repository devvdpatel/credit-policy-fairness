"""Download the UCI file and check it is the one this project was built on.

Usage:  python scripts/download_data.py [--url URL]

Source: UCI Machine Learning Repository, dataset 350, CC BY 4.0
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
"""

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str = config.UCI_ZIP_URL, dest: Path = config.RAW_XLS) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        xls_names = [n for n in archive.namelist() if n.lower().endswith(".xls")]
        if len(xls_names) != 1:
            raise RuntimeError(f"Expected one .xls file in the archive, found: {archive.namelist()}")
        dest.write_bytes(archive.read(xls_names[0]))
    return dest


def check(path: Path = config.RAW_XLS) -> str:
    """Return 'exact' if the file matches the tested hash, 'content' if only the content checks pass."""
    if sha256(path) == config.EXPECTED_SHA256:
        return "exact"
    from src.data import read_raw

    df = read_raw(path)
    rows, defaults = len(df), int(df["default payment next month"].sum())
    if (rows, defaults) != (config.EXPECTED_ROWS, config.EXPECTED_DEFAULTS):
        raise RuntimeError(f"File content differs from the UCI documentation: {rows} rows, {defaults} defaults")
    return "content"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=config.UCI_ZIP_URL)
    args = parser.parse_args()
    try:
        path = download(args.url)
        result = check(path)
    except Exception as err:  # report any download or format problem plainly
        sys.exit(f"Download failed: {err}\nYou can also download the zip by hand from "
                 f"{config.UCI_ZIP_URL} and put the .xls at {config.RAW_XLS}")
    if result == "exact":
        print(f"Saved {path} (SHA-256 matches the tested file)")
    else:
        print(f"Saved {path}. SHA-256 differs from the tested file but row and default counts match "
              f"the UCI documentation ({config.EXPECTED_ROWS:,} rows, {config.EXPECTED_DEFAULTS:,} defaults).")
