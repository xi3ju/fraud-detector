"""Download the real credit card fraud dataset (Kaggle ULB, mlg-ulb/creditcardfraud).

Tries, in order:
  1. The public TensorFlow mirror (no account needed):
     https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
  2. The Kaggle CLI, if ~/.kaggle/kaggle.json exists (needs a free Kaggle account).

Usage:
    python download_data.py

The file lands at data/creditcard.csv (284,807 rows, 492 fraud).
If both methods fail, the script tells you how to get the CSV by hand in
about one minute from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "creditcard.csv"
MIRROR_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
# SHA-256 of the original Kaggle CSV, as published by the TensorFlow mirror docs.
EXPECTED_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492


def check_csv(path: Path) -> bool:
    """Verify the file is the real dataset: 284,807 rows, 492 fraud."""
    import pandas as pd

    df = pd.read_csv(path, usecols=["Class"])
    n_rows, n_fraud = len(df), int(df["Class"].sum())
    print(f"  rows: {n_rows:,} (expected {EXPECTED_ROWS:,})")
    print(f"  fraud rows: {n_fraud:,} (expected {EXPECTED_FRAUD:,})")
    return n_rows == EXPECTED_ROWS and n_fraud == EXPECTED_FRAUD


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def try_mirror() -> bool:
    print(f"Trying the public mirror:\n  {MIRROR_URL}")
    try:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MIRROR_URL, DATA)
    except Exception as exc:  # noqa: BLE001 - report and fall through
        print(f"  Mirror download failed: {exc}")
        return False
    print(f"  Downloaded {DATA.stat().st_size / 1e6:.1f} MB")
    actual_sha = sha256_of(DATA)
    print(f"  SHA-256: {actual_sha}")
    print(f"  Expected: {EXPECTED_SHA256}")
    if actual_sha != EXPECTED_SHA256:
        print("  ERROR: hash does not match the published one — not trusting this file.")
        return False
    return check_csv(DATA)


def try_kaggle() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("No Kaggle token found (~/.kaggle/kaggle.json) — skipping Kaggle CLI.")
        return False
    if shutil.which("kaggle") is None:
        print("Kaggle CLI not installed — run: pip install kaggle")
        return False
    print("Trying Kaggle CLI: kaggle datasets download -d mlg-ulb/creditcardfraud")
    out = subprocess.run(
        ["kaggle", "datasets", "download", "-d", "mlg-ulb/creditcardfraud",
         "-p", str(DATA.parent), "--unzip"],
        capture_output=True, text=True, check=False,
    )
    print(out.stdout[-500:])
    if out.returncode != 0:
        print(out.stderr[-500:])
        return False
    if not DATA.exists():
        return False
    if sha256_of(DATA) != EXPECTED_SHA256:
        print("  ERROR: Kaggle file's hash does not match the published one.")
        return False
    return check_csv(DATA)


def main() -> int:
    if DATA.exists():
        print(f"{DATA} already exists — verifying it:")
        # Hash first: row/fraud counts alone can't catch corrupted values.
        if sha256_of(DATA) == EXPECTED_SHA256 and check_csv(DATA):
            print("Dataset is good. Nothing to download.")
            return 0
        print("File looks wrong — re-downloading.")
        DATA.unlink()

    if try_mirror():
        print("\nDone — real dataset ready at data/creditcard.csv")
        return 0
    if try_kaggle():
        print("\nDone — real dataset ready at data/creditcard.csv")
        return 0

    print("""
Could not download the dataset automatically. Get it by hand in ~1 minute:
  1. Create a free account at https://www.kaggle.com (if you don't have one).
  2. Open https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  3. Click Download, unzip, and put creditcard.csv in this project's data/ folder.
  4. Re-run the notebook — it will pick the file up automatically.
""")
    return 1


if __name__ == "__main__":
    sys.exit(main())
