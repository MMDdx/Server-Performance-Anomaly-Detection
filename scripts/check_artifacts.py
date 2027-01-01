#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""بررسی سازگاری آرتیفکت‌های پروژه (سبک، بدون نیاز به اینترنت)
================================================================

این اسکریپت بررسی می‌کند که همهٔ فایل‌های خروجی پروژه (کش parquet، مدل‌های
ذخیره‌شده، JSONهای معیارها، نمودارها و مانیفست SHA-256) با هم سازگارند و
اعداد نمایش‌داده‌شده در داشبورد از اجرای واقعی کد آمده‌اند:

  ۱) وجود همهٔ فایل‌های لازم؛
  ۲) تعداد سطرها/ستون‌ها با `dataset_validation.json` یکی است؛
  ۳) تعداد برچسب‌های ناهنجاری آزمون (۸۱۷) با JSONها یکی است؛
  ۴) TP/FP/FN و Precision/Recall/F1 هر سه مدل از خود فایل parquet
     بازمحاسبه و با `results/metrics/*.json` مقایسه می‌شوند؛
  ۵) تعداد رویدادهای پیوسته (۱۲) و رویدادهای شناسایی‌شده با JSONها یکی است؛
  ۶) مدل‌های joblib بدون خطا بارگذاری می‌شوند؛
  ۷) SHA-256 همهٔ آرتیفکت‌های مانیفست با فایل‌های فعلی یکی است؛
  ۸) آزمایش تکمیلی با نتایج اصلی سازگار است.

اجرا (از ریشهٔ پروژه):
    python scripts/check_artifacts.py

خروج: کد ۰ = همه‌چیز سازگار؛ کد ۱ = ناسازگاری پیدا شد.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"

sys.path.insert(0, str(ROOT))
from src.evaluation import event_segments  # noqa: E402

MODEL_KEYS = ("zscore_baseline", "if_raw", "if_full")
PRED_COLS = {
    "zscore_baseline": "zscore_pred",
    "if_raw": "if_raw_pred",
    "if_full": "if_full_pred",
}

failures: list[str] = []
checks = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global checks
    checks += 1
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(label)


print("=" * 72)
print("بررسی سازگاری آرتیفکت‌ها — SMD machine-1-3 (فقط فایل‌های محلی)")
print("=" * 72)

# ---------------------------------------------------------------- ۱) فایل‌ها
required_files = [
    PROC / "machine-1-3_train.parquet",
    PROC / "machine-1-3_test.parquet",
    PROC / "machine-1-3_test_predictions.parquet",
    PROC / "machine-1-3_interpretation.parquet",
    PROC / "feature_description.csv",
    MODELS / "zscore_baseline.joblib",
    MODELS / "if_raw.joblib",
    MODELS / "if_full.joblib",
    MODELS / "preprocessing_pipeline.joblib",
    METRICS / "dataset_validation.json",
    METRICS / "model_config.json",
    METRICS / "run_manifest.json",
    METRICS / "model_comparison.json",
    METRICS / "supplementary_matched_threshold.json",
    ROOT / "assets" / "fonts" / "Vazirmatn-Regular.woff2",
    ROOT / "assets" / "fonts" / "Vazirmatn-Bold.woff2",
]
for name in MODEL_KEYS:
    required_files.append(METRICS / f"{name}.json")
for fig in (
    "fig_eval_01_confusion_matrices.png",
    "fig_eval_02_pr_and_roc_curves.png",
    "fig_eval_04_anomaly_timeline_best_model.png",
    "fig_eval_05_matched_threshold_comparison.png",
):
    required_files.append(FIGURES / fig)

missing = [str(p.relative_to(ROOT)) for p in required_files if not p.exists()]
check("وجود همهٔ فایل‌های لازم", not missing, f"{len(required_files)} فایل" +
      ("" if not missing else f" | ناقص: {missing}"))

# ------------------------------------------------- ۲) بارگذاری و ابعاد داده
train = pd.read_parquet(PROC / "machine-1-3_train.parquet")
test = pd.read_parquet(PROC / "machine-1-3_test.parquet")
pred = pd.read_parquet(PROC / "machine-1-3_test_predictions.parquet")
dv = json.loads((METRICS / "dataset_validation.json").read_text(encoding="utf-8"))

check("سطرهای آموزش با dataset_validation یکی است",
      len(train) == dv["train"]["rows"], f"parquet={len(train)}, json={dv['train']['rows']}")
check("سطرهای آزمون با dataset_validation یکی است",
      len(test) == dv["test"]["rows"], f"parquet={len(test)}, json={dv['test']['rows']}")
n_metric_cols = test.shape[1] - 1  # آخرین ستون، برچسب است
check("۳۸ ستون شاخص در آموزش و آزمون (آزمون + ۱ ستون برچسب)",
      train.shape[1] == dv["train"]["columns"] == 38
      and n_metric_cols == dv["test"]["columns"] == 38
      and "label" in test.columns,
      f"train={train.shape[1]}, test={test.shape[1]} (شامل label)")
check("سطرهای فایل پیش‌بینی‌ها با آزمون یکی است", len(pred) == len(test),
      f"pred={len(pred)}, test={len(test)}")
check("مجموع نقاط داده = ۴۷٬۴۰۵",
      len(train) + len(test) == 47405, f"actual={len(train) + len(test)}")

# ------------------------------------------------------- ۳) برچسب‌های واقعی
labels = test["label"].astype(int).to_numpy()
n_pos = int(labels.sum())
check("تعداد برچسب‌های ناهنجاری آزمون = ۸۱۷",
      n_pos == dv["labels"]["anomalies"] == 817, f"actual={n_pos}")
events = event_segments(labels == 1)
check("تعداد بازه‌های پیوستهٔ ناهنجاری = ۱۲", len(events) == 12,
      f"actual={len(events)}")

# ------------------------------- ۴) بازمحاسبهٔ معیارها از parquet در برابر JSON
for key in MODEL_KEYS:
    mjson = json.loads((METRICS / f"{key}.json").read_text(encoding="utf-8"))
    pjson = mjson["point"]
    y_pred = pred[PRED_COLS[key]].astype(int).to_numpy()

    tp = int(np.sum((labels == 1) & (y_pred == 1)))
    fp = int(np.sum((labels == 0) & (y_pred == 1)))
    fn = int(np.sum((labels == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    ok_counts = (
        tp == pjson["n_true_positives"]
        and fp == pjson["n_false_positives"]
        and fn == pjson["n_false_negatives"]
    )
    check(f"{key}: TP/FP/FN از parquet با JSON یکی است", ok_counts,
          f"TP={tp}, FP={fp}, FN={fn}")
    ok_scores = (
        abs(precision - pjson["precision"]) < 1e-9
        and abs(recall - pjson["recall"]) < 1e-9
        and abs(f1 - pjson["f1"]) < 1e-9
    )
    check(f"{key}: Precision/Recall/F1 بازمحاسبه‌شده با JSON یکی است", ok_scores,
          f"P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
    check(f"{key}: TP+FN = تعداد کل ناهنجاری‌ها", tp + fn == n_pos)
    n_detected = sum(1 for s, e in events if y_pred[s : e + 1].any())
    check(f"{key}: رویدادهای شناسایی‌شده با JSON یکی است",
          n_detected == mjson["event"]["n_detected_true_events"],
          f"{n_detected}/{len(events)}")

# F1 مرتب‌سازی: if_full بهترین باید باشد
f1s = {
    k: json.loads((METRICS / f"{k}.json").read_text(encoding="utf-8"))["point"]["f1"]
    for k in MODEL_KEYS
}
best = max(f1s, key=f1s.get)
check("بهترین مدل از نظر F1 نقطه‌ای = if_full", best == "if_full",
      "F1ها: " + ", ".join(f"{k}={v:.3f}" for k, v in f1s.items()))

# ------------------------------------------------------------- ۶) مدل‌ها
for name in ("zscore_baseline", "if_raw", "if_full", "preprocessing_pipeline"):
    try:
        joblib.load(MODELS / f"{name}.joblib")
        ok = True
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"       خطای بارگذاری {name}: {exc}")
    check(f"مدل {name}.joblib بارگذاری می‌شود", ok)

# --------------------------------------------------- ۷) مانیفست SHA-256
manifest = json.loads((METRICS / "run_manifest.json").read_text(encoding="utf-8"))
for fname, meta in manifest["artifacts"].items():
    path = PROC / fname if (PROC / fname).exists() else MODELS / fname
    if not path.exists():
        check(f"مانیفست: فایل {fname} موجود است", False)
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    size_ok = path.stat().st_size == meta["bytes"]
    check(f"SHA-256 و حجم {fname} با مانیفست یکی است",
          digest == meta["sha256_16"] and size_ok,
          f"sha={digest}, bytes={path.stat().st_size}")

# ------------------------------------------- ۸) سازگاری آزمایش تکمیلی
supp = json.loads(
    (METRICS / "supplementary_matched_threshold.json").read_text(encoding="utf-8")
)
supp_ok = True
for key in ("if_raw", "if_full"):
    ref = json.loads((METRICS / f"{key}.json").read_text(encoding="utf-8"))["point"]
    cfg = supp["configs"][key]["point"]
    for stat in ("precision", "recall", "f1"):
        if abs(ref[stat] - cfg[stat]) > 1e-9:
            supp_ok = False
check("آزمایش تکمیلی با نتایج اصلی سازگار است (سیاست IF بدون تغییر)", supp_ok)

# ------------------------------------------------------------------ جمع‌بندی
print("=" * 72)
if failures:
    print(f"نتیجه: {len(failures)} مورد از {checks} بررسی ناسازگار بود:")
    for f in failures:
        print(f"  ✗ {f}")
    sys.exit(1)
print(f"نتیجه: هر {checks} بررسی با موفقیت انجام شد — آرتیفکت‌ها سازگارند.")
sys.exit(0)
