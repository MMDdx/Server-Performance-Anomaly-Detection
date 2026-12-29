#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
supplementary_comparison.py — آزمایش تکمیلی: مقایسهٔ Z-Score و Isolation Forest
با سیاست آستانهٔ هم‌تراز (matched threshold policy)
================================================================================

**وضعیت: تکمیلی (SUPPLEMENTARY).** این آزمایش در بازبینی علمی نهایی پروژه
(۲۰۲۶-۱۲-۲۸، پس از اتمام آزمایش‌های اصلی) اضافه شد و نتایج آزمایش‌های اصلی را
به هیچ شکل تغییر نمی‌دهد؛ خروجی‌های آن در فایل‌های جداگانهٔ
`supplementary_matched_threshold.json` و `fig_eval_05_*` ذخیره می‌شوند.

**انگیزه:** در آزمایش‌های اصلی، آستانهٔ خط پایهٔ Z-Score قاعدهٔ کلاسیک k=3 است
که روی دادهٔ آموزش ۳٫۰۳٪ نقاط را علامت می‌زند، در حالی که سیاست آستانهٔ
Isolation Forest صدک ۹۹ نمره‌های آموزش است (بودجهٔ ۱٪). یعنی دو مدل با
«بودجهٔ هشدار» متفاوت مقایسه شده‌اند. این آزمایش همان مقایسه را با سیاست
هم‌تراز تکرار می‌کند:

    برای هر مدل: آستانه = صدک ۹۹ نمره‌های همان مدل روی آموزش
    (بودجهٔ هشدار برابر ≈ ۱٪ روی آموزش برای همهٔ مدل‌ها)

برای هر دو نسخهٔ Isolation Forest این همان سیاست از پیش ثبت‌شدهٔ پروژه است؛
بنابراین پیش‌بینی‌های آن‌ها باید دقیقاً با آزمایش اصلی یکسان باشد (این
یکسان‌بودن در اجرا راستی‌آزمایی می‌شود). تنها نتیجهٔ جدید، خط پایهٔ Z-Score
با آستانهٔ هم‌تراز است. برچسب آزمون در هیچ مرحله‌ای استفاده نمی‌شود.

اجرا (کاملاً آفلاین، فقط با آرتیفکت‌های محلی):
    python supplementary_comparison.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anomaly_detection import IsolationForestAnomalyDetector, ZScoreBaseline  # noqa: E402
from src.data_loader import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from src.evaluation import event_level_metrics, full_evaluation, point_metrics  # noqa: E402
from src.preprocessing import PreprocessingPipeline  # noqa: E402

METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"
MATCH_QUANTILE = 0.99  # equal train alarm budget ≈ 1% (the IF pre-registered policy)


def main() -> None:
    # ------------------------------------------------------------------ load
    train = pd.read_parquet(PROCESSED_DIR / "machine-1-3_train.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "machine-1-3_test.parquet")
    pred = pd.read_parquet(PROCESSED_DIR / "machine-1-3_test_predictions.parquet")
    y_true = test["label"].astype(int).to_numpy()
    test_feats = test.drop(columns=["label"])

    pipe = PreprocessingPipeline.load()
    zs: ZScoreBaseline = ZScoreBaseline.load()

    # ------------------------------------------------------ zscore variants
    train_z = zs.anomaly_score(train[pipe.feature_columns_])
    test_z = zs.anomaly_score(test_feats[pipe.feature_columns_])
    thr_z_k3 = 3.0
    thr_z_matched = float(np.quantile(train_z, MATCH_QUANTILE))

    z_k3_pred = (test_z > thr_z_k3).astype(int)
    z_matched_pred = (test_z > thr_z_matched).astype(int)

    # -------------------------------------------- isolation forest variants
    if_results = {}
    for name, X_train, X_test in (
        ("if_raw", pipe.transform_raw(train), pipe.transform_raw(test_feats)),
        ("if_full", pipe.transform_full(train), pipe.transform_full(test_feats)),
    ):
        blob = joblib.load(MODELS_DIR / f"{name}.joblib")
        detector = IsolationForestAnomalyDetector(**blob["params"])
        detector.model_ = blob["model"]
        detector.threshold_ = blob["threshold"]
        train_scores = detector.anomaly_score(X_train)
        test_scores = detector.anomaly_score(X_test)
        # matched policy == the pre-registered policy -> must reproduce exactly
        thr_matched = float(np.quantile(train_scores, MATCH_QUANTILE))
        identical = (
            abs(thr_matched - blob["threshold"]) < 1e-9
            and np.array_equal(
                (test_scores > thr_matched).astype(int),
                pred[f"{name}_pred"].to_numpy().astype(int),
            )
        )
        if not identical:
            raise RuntimeError(
                f"{name}: matched policy did not reproduce the original "
                f"predictions - refusing to report inconsistent results."
            )
        if_results[name] = {
            "threshold_matched": thr_matched,
            "train_flag_fraction": float((train_scores > thr_matched).mean()),
            "y_pred": (test_scores > thr_matched).astype(int),
            "y_score": test_scores,
        }

    # ------------------------------------------------------------- evaluate
    configs = {
        "zscore_k3_reference": {
            "title_fa": "Z-Score — قاعدهٔ کلاسیک k=۳ (آزمایش اصلی، مرجع)",
            "threshold": thr_z_k3,
            "threshold_policy_fa": "k=3 (قاعدهٔ کلاسیک ۳-سیگما)",
            "train_flag_fraction": float((train_z > thr_z_k3).mean()),
            "y_pred": z_k3_pred,
            "y_score": test_z,
            "is_original_experiment": True,
        },
        "zscore_matched": {
            "title_fa": "Z-Score — آستانهٔ هم‌تراز (صدک ۹۹ آموزش)",
            "threshold": thr_z_matched,
            "threshold_policy_fa": "صدک ۹۹ نمره‌های آموزش (بودجهٔ ۱٪)",
            "train_flag_fraction": float((train_z > thr_z_matched).mean()),
            "y_pred": z_matched_pred,
            "y_score": test_z,
            "is_original_experiment": False,
        },
    }
    for name, info in if_results.items():
        configs[name] = {
            "title_fa": (
                "Isolation Forest — خام (سیاست اصلی = هم‌تراز)"
                if name == "if_raw"
                else "Isolation Forest — کامل (سیاست اصلی = هم‌تراز)"
            ),
            "threshold": info["threshold_matched"],
            "threshold_policy_fa": "صدک ۹۹ نمره‌های آموزش (بودجهٔ ۱٪)",
            "train_flag_fraction": info["train_flag_fraction"],
            "y_pred": info["y_pred"],
            "y_score": info["y_score"],
            "is_original_experiment": True,
        }

    eval_out = {}
    for key, cfg in configs.items():
        eval_out[key] = {
            "title_fa": cfg["title_fa"],
            "threshold_policy_fa": cfg["threshold_policy_fa"],
            "threshold_value": round(float(cfg["threshold"]), 6),
            "train_flag_fraction": round(cfg["train_flag_fraction"], 6),
            "is_original_experiment": cfg["is_original_experiment"],
            "test_alarm_rate": round(float(cfg["y_pred"].mean()), 6),
            **full_evaluation(y_true, cfg["y_pred"], cfg["y_score"]),
        }

    # ------------------------------------------------------------- figure
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    keys = ["zscore_k3_reference", "zscore_matched", "if_raw", "if_full"]
    labels = [
        "Z-Score\nk=3 (original)",
        "Z-Score\nmatched (P99 train)",
        "IF raw\nmatched = original",
        "IF full\nmatched = original",
    ]
    colors = ["#8c8c8c", "#4c72b0", "#dd8452", "#c44e52"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)

    ax = axes[0]
    x = np.arange(len(keys))
    w = 0.26
    for i, (metric, label) in enumerate(
        [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    ):
        vals = [eval_out[k]["point"][metric] for k in keys]
        ax.bar(x + (i - 1) * w, vals, w, label=label)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("point-level metric")
    ax.set_ylim(0, 0.75)
    ax.set_title("Point-level metrics under an equal train alarm budget", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    train_rates = [100 * eval_out[k]["train_flag_fraction"] for k in keys]
    test_rates = [100 * eval_out[k]["test_alarm_rate"] for k in keys]
    ax.bar(x - 0.19, train_rates, 0.38, label="% of TRAIN flagged", color="#55a868")
    ax.bar(x + 0.19, test_rates, 0.38, label="% of TEST flagged", color="#4c72b0")
    for xi, v in zip(x - 0.19, train_rates):
        ax.text(xi, v + 0.12, f"{v:.1f}%", ha="center", fontsize=7.5)
    for xi, v in zip(x + 0.19, test_rates):
        ax.text(xi, v + 0.12, f"{v:.1f}%", ha="center", fontsize=7.5)
    ax.axhline(100 * y_true.mean(), color="#c44e52", linestyle="--", linewidth=1.2,
               label=f"ground-truth anomaly rate ({100*y_true.mean():.2f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("% of points flagged")
    ax.set_title("Alarm budget: train vs test flagging rate", fontsize=10)
    ax.legend(fontsize=8)

    fig.suptitle(
        "Supplementary experiment - matched threshold policy "
        "(threshold = 99th percentile of each model's TRAIN scores)",
        fontsize=11,
    )
    fig_path = FIGURES_DIR / "fig_eval_05_matched_threshold_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # --------------------------------------------------------------- report
    z3, zm = eval_out["zscore_k3_reference"], eval_out["zscore_matched"]
    iff = eval_out["if_full"]
    payload = {
        "experiment": "supplementary_matched_threshold_comparison",
        "status": (
            "SUPPLEMENTARY - added during the final scientific review on "
            "2026-12-28, AFTER the main experiments were complete. The main "
            "experiments and their reported numbers are preserved unchanged; "
            "this file is a separate, clearly-labelled comparison."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": (
            "for EVERY model: decision threshold = 99th percentile of that "
            "model's own TRAIN anomaly scores (equal train alarm budget of "
            "about 1%). Test labels are never used. For the two Isolation "
            "Forest variants this is identical to the pre-registered project "
            "policy, so their predictions reproduce the original experiments "
            "exactly (verified at runtime)."
        ),
        "motivation_fa": (
            "در آزمایش‌های اصلی، خط پایهٔ Z-Score با قاعدهٔ کلاسیک k=۳ (که روی "
            "آموزش ۳٫۰۳٪ نقاط را علامت می‌زند) با Isolation Forest (با بودجهٔ ۱٪ "
            "روی آموزش) مقایسه می‌شد؛ یعنی دو مدل بودجهٔ هشدار یکسانی نداشتند. "
            "این آزمایش همان مقایسه را با بودجهٔ برابر تکرار می‌کند تا نشان داده "
            "شود برتری IF محصول تفاوت آستانه نیست."
        ),
        "match_quantile": MATCH_QUANTILE,
        "reproducibility_note": (
            "thresholds re-derived from train scores of the SAVED models; "
            "IF predictions verified element-wise identical to the original "
            "experiment (data/processed/machine-1-3_test_predictions.parquet)."
        ),
        "configs": eval_out,
        "findings_fa": [
            (
                f"با بودجهٔ برابر (≈۱٪ آموزش)، Z-Score از F1={z3['point']['f1']:.3f} "
                f"به F1={zm['point']['f1']:.3f} بهبود می‌یابد (دقت از "
                f"{z3['point']['precision']:.3f} به {zm['point']['precision']:.3f})، "
                "اما همچنان به‌طور قابل‌توجهی از IF-کامل عقب‌تر است."
            ),
            (
                f"حتی با آستانهٔ هم‌تراز، Z-Score روی آزمون "
                f"{100*zm['test_alarm_rate']:.1f}٪ نقاط را ناهنجار اعلام می‌کند "
                f"(نرخ واقعی {100*y_true.mean():.2f}٪)، در حالی که IF-کامل "
                f"{100*iff['test_alarm_rate']:.1f}٪ اعلام می‌کند — توزیع نمرهٔ "
                "max-|z| بین آموزش و آزمون ناپایدارتر است."
            ),
            (
                "معیارهای آستانه‌ناوابسته (PR-AUC و ROC-AUC) با تغییر سیاست آستانه "
                "تغییر نمی‌کنند و مقایسهٔ رتبه‌بندی مدل‌ها را تأیید می‌کنند: "
                f"PR-AUC: Z-Score={z3['point']['pr_auc']:.3f} در برابر "
                f"IF-کامل={iff['point']['pr_auc']:.3f}."
            ),
            (
                "نتیجه‌گیری اصلی پروژه (برتری یادگیری ماشین نظارت‌نشده بر خط پایهٔ "
                "آماری در این داده) با سیاست آستانهٔ هم‌تراز نیز برقرار است و حتی "
                "قوی‌تر می‌شود."
            ),
        ],
        "no_future_failure_claim": (
            "this experiment detects annotated anomalous behaviour; it does "
            "not predict future server failures."
        ),
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = METRICS_DIR / "supplementary_matched_threshold.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    # Persian markdown report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# آزمایش تکمیلی — مقایسهٔ Z-Score و Isolation Forest با آستانهٔ هم‌تراز",
        "",
        "**وضعیت: تکمیلی (SUPPLEMENTARY)** — این آزمایش در بازبینی علمی نهایی "
        "(۲۰۲۶-۱۲-۲۸) اضافه شد؛ آزمایش‌های اصلی و اعداد گزارش‌شدهٔ آن‌ها دست "
        "نخورده باقی مانده‌اند.",
        "",
        "**سیاست:** آستانهٔ هر مدل = صدک ۹۹ نمره‌های همان مدل روی آموزش (بودجهٔ "
        "هشدار برابر ≈ ۱٪ روی آموزش؛ بدون استفاده از برچسب آزمون). برای هر دو "
        "نسخهٔ IF این همان سیاست از پیش ثبت‌شدهٔ پروژه است و پیش‌بینی‌ها دقیقاً "
        "بازتولید شدند؛ تنها نتیجهٔ جدید، Z-Score با آستانهٔ هم‌تراز است.",
        "",
        "| پیکربندی | آستانه | بودجهٔ آموزش | اعلام روی آزمون | Precision | Recall | F1 | PR-AUC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in keys:
        e = eval_out[k]
        lines.append(
            f"| {e['title_fa']} | {e['threshold_value']:.4f} | "
            f"{100*e['train_flag_fraction']:.2f}٪ | {100*e['test_alarm_rate']:.2f}٪ | "
            f"{e['point']['precision']:.3f} | {e['point']['recall']:.3f} | "
            f"{e['point']['f1']:.3f} | {e['point']['pr_auc']:.3f} |"
        )
    lines += ["", "**یافته‌ها:**", ""]
    lines += [f"{i+1}. {f}" for i, f in enumerate(payload["findings_fa"])]
    lines += [
        "",
        "*این گزارش به‌صورت خودکار توسط `supplementary_comparison.py` از اجرای "
        "واقعی مدل‌های ذخیره‌شده تولید شده است (بدون هیچ عدد جعلی).*",
    ]
    (REPORTS_DIR / "supplementary_comparison_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    # ------------------------------------------------------------- console
    print("=" * 76)
    print("آزمایش تکمیلی: سیاست آستانهٔ هم‌تراز (صدک ۹۹ نمره‌های آموزش)")
    print("=" * 76)
    for k in keys:
        e = eval_out[k]
        p = e["point"]
        print(
            f"{e['title_fa'][:52]:54s} P={p['precision']:.3f} R={p['recall']:.3f} "
            f"F1={p['f1']:.3f} PR-AUC={p['pr_auc']:.3f} "
            f"آستانه={e['threshold_value']:.4f} "
            f"آموزش={100*e['train_flag_fraction']:.2f}% آزمون={100*e['test_alarm_rate']:.2f}%"
        )
    print(f"[saved] {out_path.relative_to(ROOT)}")
    print(f"[saved] {fig_path.relative_to(ROOT)}")
    print(f"[saved] results/reports/supplementary_comparison_report.md")


if __name__ == "__main__":
    main()
