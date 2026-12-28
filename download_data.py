#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
download_data.py
================
Download ONLY the files of machine-1-3 from the Server Machine Dataset (SMD)
that are used in this project. The full SMD archive (28 machines) is NOT
downloaded.

Files downloaded (three required + one optional):
  1. train/machine-1-3.txt                 (training data, no labels)
  2. test/machine-1-3.txt                  (testing data)
  3. test_label/machine-1-3.txt            (binary anomaly labels for the test set)
  4. interpretation_label/machine-1-3.txt  (optional: which dimensions contribute
                                            to each labelled anomaly)

Raw files are stored under data/raw/ . They are intentionally NOT included in
the final project ZIP (dataset redistribution is avoided; only derived
artifacts under data/processed/ are shipped).

Source: https://github.com/NetManAIOps/OmniAnomaly (ServerMachineDataset)

Usage:
    python download_data.py

The script uses only the Python standard library, so it can be run before
installing the project requirements.
"""

from __future__ import annotations

import re
import sys
import time
import urllib.request
from pathlib import Path

MACHINE = "machine-1-3"
BASE_URL = ("https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/"
            "master/ServerMachineDataset")

# split name -> (url, expected number of columns, is_optional)
FILES = {
    "train": (f"{BASE_URL}/train/{MACHINE}.txt", 38, False),
    "test": (f"{BASE_URL}/test/{MACHINE}.txt", 38, False),
    "test_label": (f"{BASE_URL}/test_label/{MACHINE}.txt", 1, False),
    # interpretation_label format: one line per anomaly event, e.g. "392-416:12,15"
    "interpretation_label": (f"{BASE_URL}/interpretation_label/{MACHINE}.txt", 0, True),
}

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"


def human_size(num_bytes: int) -> str:
    """Format a byte count in a human-friendly way."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:,.1f} {unit}"
        size /= 1024.0
    return f"{size:,.1f} TB"


def fetch(url: str, dest: Path, retries: int = 3, timeout: int = 120) -> int:
    """Download `url` to `dest` with simple retry logic. Returns byte count."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = response.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return len(data)
        except Exception as exc:  # noqa: BLE001 - report any network failure
            last_error = exc
            print(f"    attempt {attempt}/{retries} failed: {exc}")
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {url}: {last_error}")


def read_lines(path: Path) -> list[list[str]]:
    """Read a whitespace/comma separated SMD file into a list of rows."""
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(line.split(","))
    return rows


def validate(split_rows: dict[str, list[list[str]]]) -> list[str]:
    """Run the dataset validation checks required by the project plan."""
    problems: list[str] = []

    for split, expected_cols in (("train", 38), ("test", 38), ("test_label", 1)):
        if split not in split_rows:
            problems.append(f"{split}: file missing")
            continue
        rows = split_rows[split]
        bad_rows = [i for i, r in enumerate(rows) if len(r) != expected_cols]
        if bad_rows:
            problems.append(
                f"{split}: {len(bad_rows)} row(s) do not have {expected_cols} "
                f"columns (first bad row index: {bad_rows[0]})"
            )

    if "train" in split_rows and "test" in split_rows and "test_label" in split_rows:
        n_train, n_test, n_label = (
            len(split_rows["train"]),
            len(split_rows["test"]),
            len(split_rows["test_label"]),
        )
        if n_label != n_test:
            problems.append(
                f"test_label has {n_label} rows but test has {n_test} rows"
            )
        values = {v for row in split_rows["test_label"] for v in row}
        if not values <= {"0", "1"}:
            problems.append(f"test_label contains non-binary values: {sorted(values)[:5]}")

    if "interpretation_label" in split_rows:
        # Format (documented in the SMD README): one line per anomaly event:
        #   <start>-<end>:<dim1>,<dim2>,...   (row range in the test set,
        #   0-based inclusive, followed by the contributing dimension indices)
        pattern = re.compile(r"^(\d+)-(\d+):([\d,]+)$")
        bad = 0
        for row in split_rows["interpretation_label"]:
            text = ",".join(row)
            match = pattern.match(text)
            if not match:
                bad += 1
                continue
            dims = [int(d) for d in match.group(3).split(",")]
            if any(d < 0 or d > 37 for d in dims):
                bad += 1
        if bad:
            problems.append(
                f"interpretation_label: {bad} line(s) do not match the "
                "'start-end:dim1,dim2,...' format with dimensions in 0..37"
            )

    return problems


def main() -> int:
    print("=" * 68)
    print(f"Downloading SMD files for entity: {MACHINE} (only this machine)")
    print(f"Source repository: https://github.com/NetManAIOps/OmniAnomaly")
    print("=" * 68)

    for split, (url, _cols, optional) in FILES.items():
        dest = RAW_DIR / split / f"{MACHINE}.txt"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {split:<22} already exists ({human_size(dest.stat().st_size)})")
            continue
        print(f"[get ] {split:<22} {url}")
        try:
            n = fetch(url, dest)
        except Exception as exc:  # noqa: BLE001
            if optional:
                print(f"[warn] optional file could not be downloaded: {exc}")
                continue
            print(f"[fail] {exc}")
            return 1
        print(f"[ok  ] {split:<22} saved {human_size(n)} -> {dest}")

    print("-" * 68)
    print("Validating downloaded files ...")

    split_rows: dict[str, list[list[str]]] = {}
    for split in FILES:
        path = RAW_DIR / split / f"{MACHINE}.txt"
        if path.exists():
            split_rows[split] = read_lines(path)

    problems = validate(split_rows)
    if problems:
        print("VALIDATION FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1

    n_train = len(split_rows.get("train", []))
    n_test = len(split_rows.get("test", []))
    n_label = len(split_rows.get("test_label", []))
    anomalies = sum(int(v) for row in split_rows.get("test_label", []) for v in row)
    print(f"  train rows           : {n_train:,} x 38 columns")
    print(f"  test rows            : {n_test:,} x 38 columns")
    print(f"  test_label rows      : {n_label:,} (aligned: {n_label == n_test})")
    print(f"  labelled anomalies   : {anomalies:,} "
          f"({100.0 * anomalies / max(n_label, 1):.2f}% of test points)")
    if "interpretation_label" in split_rows:
        print(f"  interpretation_label : available "
              f"({len(split_rows['interpretation_label'])} anomaly events, "
              f"format 'start-end:dims')")
    print("All validation checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
