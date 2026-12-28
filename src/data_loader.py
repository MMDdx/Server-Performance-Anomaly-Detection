"""
data_loader.py
==============
Loading and describing the machine-1-3 subset of the Server Machine Dataset (SMD).

The raw SMD files contain NO header row. The 38 metric names used in this
project come from the dataset author's reply, reproduced in community
documentation (CSDN blog post, id 137631660, which quotes the author's answer).
The mapping order cannot be independently verified against an official header
file, because none exists; this limitation is documented explicitly in the
project documentation (docs/METHODOLOGY.md, section on dataset metadata).

Dataset source:
    Su et al., "Robust Anomaly Detection for Multivariate Time Series through
    Stochastic Recurrent Neural Network", KDD 2019.
    https://github.com/NetManAIOps/OmniAnomaly
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Project paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

MACHINE_ID = "machine-1-3"

# --------------------------------------------------------------------------
# The 38 documented metric names (order as in the author's reply, see module
# docstring). Persian descriptions follow the same source; entries whose exact
# meaning/unit is NOT confirmed by the source are marked explicitly.
# --------------------------------------------------------------------------
METRIC_NAMES: list[str] = [
    # CPU / system load (4)
    "cpu_r", "load_1", "load_5", "load_15",
    # Memory (4)
    "mem_shmem", "mem_u", "mem_u_e", "total_mem",
    # Disk I/O (8)
    "disk_q", "disk_r", "disk_rb", "disk_svc",
    "disk_u", "disk_w", "disk_wa", "disk_wb",
    # Swap activity (2)
    "si", "so",
    # Network interface eth1 (4)
    "eth1_fi", "eth1_fo", "eth1_pi", "eth1_po",
    # TCP (12)
    "tcp_tw", "tcp_use", "active_opens", "curr_estab", "in_errs", "in_segs",
    "listen_overflows", "out_rsts", "out_segs", "passive_opens",
    "retransegs", "tcp_timeouts",
    # UDP (4)
    "udp_in_dg", "udp_out_dg", "udp_rcv_buf_errs", "udp_snd_buf_errs",
]

METRIC_GROUPS: dict[str, list[str]] = {
    "CPU / system load": METRIC_NAMES[0:4],
    "Memory": METRIC_NAMES[4:8],
    "Disk I/O": METRIC_NAMES[8:16],
    "Swap activity": METRIC_NAMES[16:18],
    "Network interface (eth1)": METRIC_NAMES[18:22],
    "TCP": METRIC_NAMES[22:34],
    "UDP": METRIC_NAMES[34:38],
}

METRIC_DESCRIPTIONS: dict[str, str] = {
    "cpu_r": "طول صف آماده‌به‌اجرای CPU (تعداد فرایندهای در انتظار CPU)",
    "load_1": "میانگین بار سیستم در ۱ دقیقهٔ گذشته",
    "load_5": "میانگین بار سیستم در ۵ دقیقهٔ گذشته",
    "load_15": "میانگین بار سیستم در ۱۵ دقیقهٔ گذشته",
    "mem_shmem": "میزان حافظهٔ اشتراکی (shared memory)",
    "mem_u": "میزان حافظهٔ مصرفی",
    "mem_u_e": "معنای دقیق در منبع مستند نشده؛ احتمالاً پیک حافظهٔ مصرفی (عدم قطعیت: بله)",
    "total_mem": "کل ظرفیت حافظه",
    "disk_q": "طول صف ورودی/خروجی دیسک",
    "disk_r": "نرخ خواندن دیسک",
    "disk_rb": "میزان خواندن از دیسک (بایت)",
    "disk_svc": "زمان سرویس‌دهی دیسک",
    "disk_u": "نرخ بهره‌برداری از دیسک",
    "disk_w": "نرخ نوشتن روی دیسک",
    "disk_wa": "درصد زمان انتظار CPU برای ورودی/خروجی دیسک",
    "disk_wb": "میزان نوشتن روی دیسک (بایت)",
    "si": "نرخ انتقال از دیسک به حافظه (swap-in)",
    "so": "نرخ انتقال از حافظه به دیسک (swap-out)",
    "eth1_fi": "تعداد فریم‌های ورودی رابط شبکهٔ eth1",
    "eth1_fo": "تعداد فریم‌های خروجی رابط شبکهٔ eth1",
    "eth1_pi": "ترافیک ورودی eth1 (واحد دقیق در منبع مستند نشده؛ عدم قطعیت: بله)",
    "eth1_po": "ترافیک خروجی eth1 (واحد دقیق در منبع مستند نشده؛ عدم قطعیت: بله)",
    "tcp_tw": "تعداد اتصال‌های TCP در وضعیت TIME-WAIT",
    "tcp_use": "وضعیت استفاده از اتصال‌های TCP",
    "active_opens": "تعداد اتصال‌های TCP که به‌صورت فعال آغاز شده‌اند",
    "curr_estab": "تعداد اتصال‌های TCP برقرارشده",
    "in_errs": "تعداد خطاهای ورودی",
    "in_segs": "تعداد سگمنت‌های ورودی TCP",
    "listen_overflows": "تعداد سرریز صف گوش‌دادن (listen queue)",
    "out_rsts": "تعداد بسته‌های RST خروجی TCP",
    "out_segs": "تعداد سگمنت‌های خروجی TCP",
    "passive_opens": "تعداد اتصال‌های TCP پذیرفته‌شده به‌صورت غیرفعال",
    "retransegs": "تعداد سگمنت‌های بازارسال‌شدهٔ TCP",
    "tcp_timeouts": "تعداد وقفه‌های زمانی (timeout) در TCP",
    "udp_in_dg": "تعداد دیتاگرام‌های ورودی UDP",
    "udp_out_dg": "تعداد دیتاگرام‌های خروجی UDP",
    "udp_rcv_buf_errs": "تعداد خطاهای بافر دریافت UDP",
    "udp_snd_buf_errs": "تعداد خطاهای بافر ارسال UDP",
}

METRIC_NAME_SOURCE = (
    "فایل‌های خام SMD فاقد سطر عنوان (header) هستند. نام ۳۸ متریک مطابق پاسخ "
    "منتشرشده از سوی نویسندهٔ مجموعه‌داده است که در مستندات جامعهٔ کاربری "
    "(مقالهٔ CSDN شناسهٔ 137631660، نقل قول مستقیم پاسخ نویسنده) بازتولید شده "
    "است. ترتیب نام‌ها با یک فایل رسمی عنوان‌دار قابل راستی‌آزمایی مستقل نیست، "
    "زیرا چنین فایلی منتشر نشده؛ بنابراین این نام‌ها «برچسب‌های حداکثر تلاش» "
    "هستند و این محدودیت در مستندات پروژه صریحاً ثبت شده است. "
    "منبع اصلی مجموعه‌داده: Su et al., KDD 2019 - github.com/NetManAIOps/OmniAnomaly"
)

# --------------------------------------------------------------------------
# Raw file access
# --------------------------------------------------------------------------

def raw_file(split: str) -> Path:
    """Return the path of a raw SMD file for machine-1-3.

    split: 'train' | 'test' | 'test_label' | 'interpretation_label'
    """
    return RAW_DIR / split / f"{MACHINE_ID}.txt"


def load_raw(split: str) -> pd.DataFrame:
    """Load the raw train/test matrix (38 columns, no header in the file)."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    path = raw_file(split)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw file not found: {path}\n"
            f"Run `python download_data.py` first (needs internet once)."
        )
    df = pd.read_csv(path, header=None, dtype=np.float64)
    df.columns = METRIC_NAMES
    df.index.name = "time_step"  # relative index; SMD ships no timestamps
    return df


def load_labels() -> pd.Series:
    """Load the binary anomaly labels of the test set (0 = normal, 1 = anomaly)."""
    path = raw_file("test_label")
    if not path.exists():
        raise FileNotFoundError(
            f"Label file not found: {path}\nRun `python download_data.py` first."
        )
    labels = pd.read_csv(path, header=None, dtype=np.int64).iloc[:, 0]
    labels.name = "label"
    labels.index.name = "time_step"
    return labels


def load_interpretation() -> Optional[pd.DataFrame]:
    """Load the interpretation labels (one line per labelled anomaly event).

    File format: ``<start>-<end>:<dim1>,<dim2>,...`` where the row range refers
    to the test set (the end index is EXCLUSIVE - verified empirically against
    test_label in notebook 01) and dims are 0-based column indices.
    """
    path = raw_file("interpretation_label")
    if not path.exists():
        return None
    import re

    pattern = re.compile(r"^(\d+)-(\d+):([\d,]+)$")
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            match = pattern.match(line)
            if match is None:
                continue
            start, end = int(match.group(1)), int(match.group(2))
            dims = [int(d) for d in match.group(3).split(",")]
            records.append(
                {
                    "start": start,
                    "end_exclusive": end,
                    "length": end - start,
                    "n_dims": len(dims),
                    "dims": dims,
                    "dim_names": [METRIC_NAMES[d] if d < len(METRIC_NAMES) else str(d)
                                  for d in dims],
                }
            )
    return pd.DataFrame(records)


# --------------------------------------------------------------------------
# Processed (cached) data access - enables fully offline re-runs of notebooks
# 02..05 without the raw files.
# --------------------------------------------------------------------------

def _processed_path(split: str) -> Path:
    return PROCESSED_DIR / f"{MACHINE_ID}_{split}.parquet"


def save_processed_cache() -> None:
    """Write parquet snapshots of the validated raw data + labels + events.

    These snapshots are the "processed data" shipped with the project ZIP so
    that every notebook except 01 and the Streamlit dashboard can run fully
    offline. No transformation is applied here beyond dtype casting (float32)
    - the values are identical to the raw files.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train = load_raw("train").astype(np.float32)
    train.to_parquet(_processed_path("train"))

    test = load_raw("test").astype(np.float32)
    test["label"] = load_labels().astype(np.int8).values
    test.to_parquet(_processed_path("test"))

    interp = load_interpretation()
    if interp is not None:
        interp.to_parquet(_processed_path("interpretation"))


def load_processed(split: str) -> pd.DataFrame:
    """Load a processed snapshot written by save_processed_cache()."""
    if split not in ("train", "test", "interpretation"):
        raise ValueError("split must be 'train', 'test' or 'interpretation'")
    path = _processed_path(split)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed snapshot not found: {path}\n"
            f"Either run notebook 01 once (with raw data present) or run "
            f"`python download_data.py` and then notebook 01."
        )
    return pd.read_parquet(path)
