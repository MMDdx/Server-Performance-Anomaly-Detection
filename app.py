#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py — داشبورد نمایشی پروژهٔ «تشخیص ناهنجاری در شاخص‌های عملکرد سرورها»
==========================================================================

داشبورد کلاسی برای پروژهٔ داده‌کاوی machine-1-3 (مجموعه‌دادهٔ SMD).

**حالت نمایش آفلاین (پیش‌فرض):** این داشبورد «فقط» از آرتیفکت‌های محلی
می‌خواند — کش پردازش‌شدهٔ داده در `data/processed/`، نتایج واقعی آزمایش‌ها در
`results/` و مدل‌های ذخیره‌شده در `models/`. هیچ اتصال اینترنتی و هیچ فایل
خامی لازم نیست. همهٔ اعدادی که می‌بینید خروجی واقعی اجرای دفترچه‌های پروژه
هستند؛ هیچ داده‌ای شبیه‌سازی یا جعل نشده است.

اجرا:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt

st.set_page_config(
    page_title="تشخیص ناهنجاری سرور — machine-1-3",
    page_icon="🖥️",
    layout="wide",
)

# ------------------------------------------------------------------ RTL styling
st.markdown(
    """
    <style>
      html, body, [class*="css"], [class*="st-"], .stMarkdown, p, span, li, label {
        font-family: "Vazirmatn", "Segoe UI", Tahoma, "Iranian Sans", sans-serif;
      }
      section[data-testid="stSidebar"] * { text-align: right; }
      .stTabs [data-baseweb="tab-list"] { flex-direction: row-reverse; }
      div[data-testid="stDataFrame"] { direction: ltr; }
      .rtl { direction: rtl; text-align: right; }
      .footer { direction: rtl; text-align: center; color: #888; font-size: 0.8em; margin-top: 2em; }
    </style>
    """,
    unsafe_allow_html=True,
)

COLORS = {"normal": "#4c72b0", "anomaly": "#c44e52", "pred": "#2f2f2f"}


# ------------------------------------------------------------------ data loading
@st.cache_data(show_spinner=False)
def load_all() -> dict:
    """Load every artifact the dashboard needs (all offline, all real)."""
    proc = ROOT / "data" / "processed"
    metrics_dir = ROOT / "results" / "metrics"

    required = [
        proc / "machine-1-3_train.parquet",
        proc / "machine-1-3_test.parquet",
        proc / "machine-1-3_test_predictions.parquet",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "فایل‌های پردازش‌شده یافت نشدند: " + ", ".join(missing)
        )

    train = pd.read_parquet(proc / "machine-1-3_train.parquet")
    test = pd.read_parquet(proc / "machine-1-3_test.parquet")
    pred = pd.read_parquet(proc / "machine-1-3_test_predictions.parquet")

    model_metrics = {}
    for name in ("zscore_baseline", "if_raw", "if_full"):
        path = metrics_dir / f"{name}.json"
        if path.exists():
            model_metrics[name] = json.loads(path.read_text(encoding="utf-8"))

    config_path = metrics_dir / "model_config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.exists()
        else {}
    )

    interp = None
    interp_path = proc / "machine-1-3_interpretation.parquet"
    if interp_path.exists():
        interp = pd.read_parquet(interp_path)

    return {
        "train": train,
        "test": test,
        "pred": pred,
        "metrics": model_metrics,
        "config": config,
        "interp": interp,
    }


try:
    data = load_all()
except FileNotFoundError as exc:
    st.error(
        f"⚠️ {exc}\n\n"
        "داشبورد از فایل‌های `data/processed/` و `results/` می‌خواند. "
        "این فایل‌ها همراه ZIP پروژه ارائه شده‌اند؛ اگر حذف شده‌اند، دفترچه‌های "
        "۰۱ تا ۰۵ را (پس از `python download_data.py`) یک‌بار اجرا کنید."
    )
    st.stop()

train, test, pred = data["train"], data["test"], data["pred"]
labels = test["label"].astype(int)
test_metrics_df = test.drop(columns=["label"])
METRICS_JSON = data["metrics"]
CONFIG = data["config"]

MODEL_TITLES = {
    "zscore_baseline": "خط پایه آماری (Z-Score، k=۳)",
    "if_raw": "Isolation Forest — ویژگی‌های خام",
    "if_full": "Isolation Forest — خام + ویژگی‌های زمانی",
}
MODEL_SHORT = {"zscore_baseline": "zscore", "if_raw": "if_raw", "if_full": "if_full"}

from src.data_loader import METRIC_GROUPS, METRIC_DESCRIPTIONS, METRIC_NAMES  # noqa: E402
from src.evaluation import event_segments  # noqa: E402

TRUE_EVENTS = event_segments(labels.to_numpy() == 1)
BEST_MODEL = max(
    METRICS_JSON, key=lambda k: METRICS_JSON[k]["point"]["f1"]
) if METRICS_JSON else None


def rtl(text: str) -> None:
    """Render a Persian (RTL) text block; supports **bold**, `code`, ### headings."""
    import re

    html = text.replace("\n\n", "<br/><br/>").replace("\n", "<br/>")
    html = re.sub(r"### (.+?)(<br/>|$)", r"<h4>\1</h4>", html)
    html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html)
    html = re.sub(r"`(.+?)`", r"<code>\1</code>", html)
    st.markdown(f'<div class="rtl">{html}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🖥️ داشبورد تشخیص ناهنجاری")
    st.caption("مجموعه‌دادهٔ SMD — موجودیت `machine-1-3`")

    st.success("🟢 حالت نمایش آفلاین فعال است\n\nهمهٔ داده‌ها و نتایج از آرتیفکت‌های محلی و واقعی خوانده می‌شوند؛ هیچ داده‌ای شبیه‌سازی نشده است.")

    raw_present = (ROOT / "data" / "raw" / "train" / "machine-1-3.txt").exists()
    st.markdown(
        "**وضعیت فایل‌ها:**\n"
        f"- دادهٔ پردازش‌شده: `موجود` ✅\n"
        f"- نتایج آزمایش: `موجود` ✅\n"
        f"- دادهٔ خام: {'موجود ✅' if raw_present else 'موجود نیست (برای داشبورد لازم نیست)'}"
    )

    if CONFIG:
        st.markdown("---")
        st.markdown("**پیکربندی آزمایش‌ها**")
        st.markdown(
            f"- seed تصادفی: `{CONFIG.get('random_state', 42)}`\n"
            f"- آستانهٔ IF-خام: `{CONFIG.get('if_raw', {}).get('threshold', '—')}`\n"
            f"- آستانهٔ IF-کامل: `{CONFIG.get('if_full', {}).get('threshold', '—')}`\n"
            f"- سیاست آستانه: صدک ۹۹ نمره‌های **آموزش**"
        )

    st.markdown("---")
    st.caption("پروژهٔ درسی داده‌کاوی — فقط برای مقاصد آموزشی")

# ------------------------------------------------------------------ header
st.markdown(
    "<h1 style='text-align: right;'>تشخیص ناهنجاری در شاخص‌های عملکرد سرورها</h1>",
    unsafe_allow_html=True,
)
rtl(
    "داده‌کاوی و یادگیری ماشینِ **نظارت‌نشده** روی ۳۸ متریکِ پایش سرور "
    "(`machine-1-3` از مجموعه‌دادهٔ Server Machine Dataset) — با خط پایهٔ آماری ۳-سیگما و "
    "Isolation Forest. همهٔ نتایج، خروجی واقعی اجرای پروژه هستند."
)

tab_overview, tab_series, tab_anomaly, tab_eval, tab_about = st.tabs(
    ["📋 نمای کلی", "📈 سری‌های زمانی", "🚨 ناهنجاری‌ها", "📊 ارزیابی مدل‌ها", "ℹ️ دربارهٔ پروژه"]
)

# ================================================================== overview
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("متریک‌های پایش", "۳۸", "۳۴ متریک دارای سیگنال")
    c2.metric("نقاط داده", f"{len(train) + len(test):,}", f"آموزش {len(train):,} + آزمون {len(test):,}")
    c3.metric("نقاط ناهنجار (آزمون)", f"{int(labels.sum()):,}", f"{100 * labels.mean():.2f}٪ از آزمون")
    c4.metric("رویدادهای ناهنجاری", str(len(TRUE_EVENTS)), "بازه‌های پیوستهٔ برچسب‌خورده")

    rtl(
        "### ۳۸ متریک پایش (نام‌ها منبع جامعهٔ کاربری — رسمی راستی‌آزمایی‌نشده)\n"
        "فایل‌های خام SMD بدون هدرند؛ این نام‌ها از پاسخ نویسندهٔ مجموعه‌داده (بازتولید در "
        "مستندات جامعهٔ کاربری) گرفته شده و **تأیید رسمی ندارند**. ستون «اندیس ستون» مرجع "
        "قطعی هر متریک در فایل خام است؛ برای متریک‌های با معنای نامعلوم، همان اندیس ملاک است."
    )
    rows = []
    for group, metrics in METRIC_GROUPS.items():
        for m in metrics:
            note = METRIC_DESCRIPTIONS.get(m, "")
            uncertain = "بله — اندیس ملاک" if "عدم قطعیت: بله" in note else "—"
            rows.append(
                {
                    "اندیس ستون (فایل خام)": METRIC_NAMES.index(m),
                    "متریک": m,
                    "گروه": group,
                    "توضیح": note,
                    "عدم قطعیت معنا": uncertain,
                }
            )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, height=420)

    with st.expander("🔍 محدودیت‌های مستندشدهٔ متادیتای داده (مهم برای داوری علمی)"):
        rtl(
            "۱. فایل‌های خام SMD بدون سطر عنوان منتشر شده‌اند؛ نام متریک‌ها از پاسخ نویسندهٔ "
            "مجموعه‌داده (بازتولید در مستندات جامعهٔ کاربری) گرفته شده، **تأیید رسمی ندارند** و "
            "ترتیب آن‌ها با فایل رسمی عنوان‌دار قابل راستی‌آزمایی مستقل نیست؛ ارجاع دقیق به "
            "متریک‌ها با «اندیس ستون» در فایل خام انجام می‌شود.\n\n"
            "۲. مقادیر از قبل به بازهٔ [۰،۱] نرمال شده‌اند؛ واحدهای فیزیکی اصلی موجود نیستند.\n\n"
            "۳. فایل‌ها فاقد مُهر زمانی‌اند؛ اندیس‌ها «دقیقهٔ نسبی» هستند.\n\n"
            "۴. برچسب نقطه‌ای فقط برای نیمهٔ آزمون وجود دارد (مدل‌ها نظارت‌نشده‌اند). دادهٔ آموزش "
            "«تأییدشدهٔ عادی» نیست؛ صرفاً به‌عنوان مرجعِ عمدتاً-عادی رفتار سرور استفاده می‌شود.\n\n"
            "۵. برچسب «ناهنجاری» به معنای خرابی آیندهٔ سرویس نیست."
        )

# ================================================================== time series
with tab_series:
    rtl("**سری زمانی متریک‌ها** — یک یا چند متریک انتخاب کنید؛ نمودار از کش پردازش‌شدهٔ محلی رسم می‌شود.")
    split = st.radio("بازهٔ داده:", ["آموزش (بدون برچسب)", "آزمون (با برچسب)"], horizontal=True)
    df_plot = train if split.startswith("آموزش") else test_metrics_df

    default_metrics = [m for m in ("cpu_r", "mem_u", "disk_u", "eth1_fi") if m in df_plot.columns]
    chosen = st.multiselect(
        "متریک‌ها (حداکثر ۴ توصیه می‌شود):",
        options=list(df_plot.columns),
        default=default_metrics[:4],
        max_selections=6,
    )

    window = st.slider(
        "طول پنجرهٔ نمایش (دقیقه):", 500, len(df_plot), min(4000, len(df_plot)), step=500
    )
    start = st.slider("دقیقهٔ شروع پنجره:", 0, max(0, len(df_plot) - window), 0, step=100)
    sl = slice(start, start + window)

    if chosen:
        fig, axes = plt.subplots(
            len(chosen), 1, figsize=(11, 2.1 * len(chosen)), sharex=True,
            squeeze=False, constrained_layout=True,
        )
        show_labels = split.startswith("آزمون")
        for ax, col in zip(axes.ravel(), chosen):
            ax.plot(df_plot.index[sl], df_plot[col].values[sl], linewidth=0.7, color=COLORS["normal"])
            if show_labels:
                mask = labels.values[sl] == 1
                ax.fill_between(
                    df_plot.index[sl], *ax.get_ylim(), where=mask,
                    color=COLORS["anomaly"], alpha=0.35, linewidth=0,
                )
            ax.set_ylabel(col, fontsize=8)
            ax.tick_params(labelsize=7)
        axes.ravel()[-1].set_xlabel("time step (minute)")
        title = "train split" if not show_labels else "test split (red shading = ground-truth anomaly)"
        fig.suptitle(f"Server metrics - {title}", fontsize=10)
        st.pyplot(fig)
        if show_labels:
            rtl("نواحی قرمز = برچسب ناهنجاری واقعی (فقط در دادهٔ آزمون موجود است).")
    else:
        st.info("حداقل یک متریک انتخاب کنید.")

# ================================================================== anomalies
with tab_anomaly:
    rtl(
        "**مقایسهٔ پیش‌بینی مدل با برچسب واقعی** — یک مدل انتخاب کنید و روی پنجرهٔ زمانی "
        "زوم کنید. سایهٔ قرمز = ناهنجاری واقعی؛ خطوط عمودی تیره = اعلام ناهنجاری مدل."
    )
    model_key = st.radio(
        "مدل:", list(MODEL_TITLES.keys()),
        format_func=lambda k: MODEL_TITLES[k],
        index=list(MODEL_TITLES).index(BEST_MODEL) if BEST_MODEL else 0,
        horizontal=True,
    )
    col_name = f"{MODEL_SHORT[model_key]}_pred"

    metric_for_bg = st.selectbox(
        "متریک زمینهٔ نمودار:", list(test_metrics_df.columns), index=list(test_metrics_df.columns).index("disk_u")
    )

    # default window: showcase a long disk event (17016-17240)
    w_start, w_end = st.select_slider(
        "پنجرهٔ نمایش (دقیقهٔ آزمون):",
        options=range(0, len(test), 100),
        value=(16900, 17500),
    )
    sl = slice(w_start, w_end)

    fig, ax = plt.subplots(figsize=(11.5, 3.6), constrained_layout=True)
    ax.plot(
        test_metrics_df.index[sl], test_metrics_df[metric_for_bg].values[sl],
        linewidth=0.8, color=COLORS["normal"], label=metric_for_bg,
    )
    mask_true = labels.values[sl] == 1
    ax.fill_between(
        test_metrics_df.index[sl], *ax.get_ylim(), where=mask_true,
        color=COLORS["anomaly"], alpha=0.35, linewidth=0, label="ground-truth anomaly",
    )
    pred_idx = np.flatnonzero(pred[col_name].values[sl] == 1) + w_start
    ax.plot(
        pred_idx, np.full(len(pred_idx), ax.get_ylim()[0] + 0.02 * np.diff(ax.get_ylim())[0]),
        "|", color=COLORS["pred"], markersize=10, label=f"model prediction ({model_key})",
    )
    ax.set_xlabel("time step (minute)")
    ax.set_title(f"Anomaly detection window [{w_start}, {w_end}] - {MODEL_TITLES[model_key]}", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    st.pyplot(fig)

    # in-window stats
    y_w = labels.values[sl]
    p_w = pred[col_name].values[sl]
    tp = int(((y_w == 1) & (p_w == 1)).sum())
    fp = int(((y_w == 0) & (p_w == 1)).sum())
    fn = int(((y_w == 1) & (p_w == 0)).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("نقاط ناهنجار واقعی در پنجره", f"{int(y_w.sum()):,}")
    c2.metric("اعلام مدل در پنجره", f"{int(p_w.sum()):,}")
    c3.metric("شناسایی درست (TP)", f"{tp:,}")
    c4.metric("هشدار کاذب / ازدست‌رفته", f"{fp:,} / {fn:,}")

    rtl("### وضعیت شناسایی ۱۲ رویداد واقعی توسط مدل‌ها")
    interp_events = {}
    if data["interp"] is not None:
        from src.data_loader import METRIC_NAMES

        interp_events = {
            int(r["start"]): [METRIC_NAMES[d] for d in r["dims"]]
            for _, r in data["interp"].iterrows()
        }
    ev_rows = []
    for s, e in TRUE_EVENTS:
        row = {
            "رویداد": f"{s}–{e}", "طول (دقیقه)": e - s + 1,
        }
        for k in MODEL_TITLES:
            cname = f"{MODEL_SHORT[k]}_pred"
            row[MODEL_TITLES[k]] = "شناسایی شد" if pred[cname].values[s : e + 1].any() else "از دست رفت"
        cause = interp_events.get(s)
        row["ابعاد عامل (فایل تفسیر)"] = (
            "، ".join(cause[:3]) + (" و…" if cause and len(cause) > 3 else "")
            if cause else "ثبت نشده"
        )
        ev_rows.append(row)
    st.dataframe(pd.DataFrame(ev_rows), use_container_width=True)

# ================================================================== evaluation
with tab_eval:
    rtl(
        "**نتایج واقعی ارزیابی** (اجرای دفترچهٔ ۰۵). **معیار اصلی عملکرد این پروژه، "
        "معیارهای نقطه‌ای است** (F1 و PR-AUC نقطه‌ای). معیارهای رویدادی و point-adjust "
        "مکمل‌اند، همیشه جداگانه گزارش می‌شوند و **هرگز** به‌عنوان عدد اصلی عملکرد ارائه نمی‌شوند."
    )
    if not METRICS_JSON:
        st.warning("فایل‌های نتایج در `results/metrics/` یافت نشدند.")
    else:
        rows = []
        for k, m in METRICS_JSON.items():
            p, e, pa = m["point"], m["event"], m["point_adjusted"]
            rows.append(
                {
                    "مدل": MODEL_TITLES[k],
                    "Precision": f"{p['precision']:.3f}",
                    "Recall": f"{p['recall']:.3f}",
                    "F1": f"{p['f1']:.3f}",
                    "PR-AUC": f"{p['pr_auc']:.3f}",
                    "ROC-AUC": f"{p['roc_auc']:.3f}",
                    "TP": f"{p['n_true_positives']:,}",
                    "FP": f"{p['n_false_positives']:,}",
                    "FN": f"{p['n_false_negatives']:,}",
                    "رویداد شناسایی‌شده": f"{e['n_detected_true_events']}/{e['n_true_events']}",
                    "Point-adjust F1 (مکمل، خوش‌بینانه)": f"{pa['point_adjusted_f1']:.3f}",
                }
            )
        st.dataframe(pd.DataFrame(rows).set_index("مدل"), use_container_width=True)
        st.caption(
            "ستون آخر (point-adjust) پروتکل خوش‌بینانهٔ ادبیات SMD است و فقط برای مقایسه با "
            "مقالات گزارش می‌شود — معیار اصلی، F1/PR-AUC نقطه‌ای است (تعریف‌ها در پایین)."
        )

        if BEST_MODEL:
            p = METRICS_JSON[BEST_MODEL]["point"]
            c1, c2, c3 = st.columns(3)
            c1.metric("بهترین مدل (F1 نقطه‌ای)", MODEL_TITLES[BEST_MODEL])
            c2.metric("F1 / PR-AUC", f"{p['f1']:.3f} / {p['pr_auc']:.3f}")
            c3.metric("رویدادهای شناسایی‌شده", f"{METRICS_JSON[BEST_MODEL]['event']['n_detected_true_events']}/۱۲")

        figs_dir = ROOT / "results" / "figures"
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(figs_dir / "fig_eval_01_confusion_matrices.png"), caption="ماتریس‌های درهم‌ریختگی (نقطه‌ای)")
        with c2:
            st.image(str(figs_dir / "fig_eval_02_pr_and_roc_curves.png"), caption="منحنی‌های Precision-Recall و ROC")

        with st.expander("📐 تعریف دقیق پروتکل‌های ارزیابی (نقطه‌ای / رویدادی / Point-Adjust)"):
            rtl(
                "**۱) معیار نقطه‌ای (Point-Level) — معیار اصلی پروژه:** هر دقیقهٔ آزمون یک تصمیم "
                "عادی/ناهنجار است. دقت (Precision) = سهم درستِ اعلام‌های مدل؛ بازیابی (Recall) = سهم "
                "ناهنجاری‌های واقعیِ شناسایی‌شده؛ F1 = میانگین همساز این دو؛ PR-AUC = عملکرد در همهٔ "
                "آستانه‌ها (به‌دلیل عدم توازن ۳٫۴۵٪، معیار آستانه‌ناوابستهٔ اصلی). چون برچسب‌های "
                "مجموعه‌داده نقطه‌ای‌اند و خروجی مدل هم باید نقطه‌ای باشد، این سخت‌گیرانه‌ترین و "
                "منصفانه‌ترین معیار است.\n\n"
                "**۲) معیار رویدادی (Event-Level) — مکمل:** «رویداد واقعی» = هر بازهٔ پیوستهٔ برچسب‌خورده "
                "(۱۲ رویداد، طول ۳ تا ۲۲۵ دقیقه). یک رویداد واقعی «شناسایی‌شده» محسوب می‌شود اگر و "
                "فقط اگر **دست‌کم یک دقیقهٔ درون بازهٔ آن** توسط مدل ناهنجار اعلام شود. یک رویداد "
                "پیش‌بینی‌شده (بازهٔ پیوستهٔ اعلام‌های مدل) «درست» است اگر با هر رویداد واقعی "
                "هم‌پوشانی داشته باشد. بازیابی رویدادی = ۱۲ ← چه سهمی شناسایی شد؛ دقت رویدادی = "
                "سهم رویدادهای پیش‌بینی‌شدهٔ درست (برای مدل‌های پر سر و صدا پایین است چون اعلام‌های "
                "پراکندهٔ آن‌ها به صدها رویداد جزئی شکسته می‌شود).\n\n"
                "**۳) Point-Adjust — فقط برای مقایسه با ادبیات، نه عملکرد واقعی:** پروتکل رایج مقالات "
                "SMD (Su et al., 2019): اگر دست‌کم یک نقطه از یک رویداد واقعی شناسایی شود، **تمام "
                "نقاط آن رویداد** «شناسایی‌شده» شمرده می‌شوند. این پروتکل ذاتاً خوش‌بینانه است؛ حتی "
                "مدلی که در هر رویداد فقط یک دقیقه را پیدا کند F1 نزدیک ۱ می‌گیرد و در ادبیات بعدی "
                "مورد نقد قرار گرفته است (Kim et al., AAAI 2022). به همین دلیل در این پروژه فقط به‌عنوان "
                "عدد مقایسه‌ای با مقالات گزارش می‌شود و مبنای هیچ تصمیم یا ادعایی نیست."
            )

        with st.expander("📖 تعریف سادهٔ معیارها"):
            from src.evaluation import METRIC_EXPLANATIONS_FA

            for text in METRIC_EXPLANATIONS_FA.values():
                rtl(f"- {text}")
            rtl(
                "- **معیار رویدادی:** هر بازهٔ پیوستهٔ ناهنجاری یک رویداد است؛ رویداد «شناسایی‌شده» یعنی "
                "دست‌کم یک نقطهٔ آن توسط مدل اعلام شده است.\n"
                "- **Point-adjust:** پروتکل ادبیات SMD؛ اگر یک نقطه از رویداد شناسایی شود کل رویداد "
                "شناسایی‌شده شمرده می‌شود (خوش‌بینانه؛ فقط برای مقایسه با مقالات)."
            )

        supp_path = ROOT / "results" / "metrics" / "supplementary_matched_threshold.json"
        if supp_path.exists():
            supp = json.loads(supp_path.read_text(encoding="utf-8"))
            with st.expander("⚖️ آزمایش تکمیلی: مقایسه با بودجهٔ هشدار برابر (سیاست آستانهٔ هم‌تراز)"):
                rtl(
                    "**برچسب: تکمیلی (SUPPLEMENTARY)** — این آزمایش در بازبینی علمی نهایی (۲۰۲۶-۱۲-۲۸) "
                    "اضافه شد؛ آزمایش‌های اصلی بالا دست‌نخورده باقی مانده‌اند.\n\n"
                    "**انگیزه:** در آزمایش اصلی، خط پایهٔ Z-Score با قاعدهٔ k=۳ (که روی آموزش ۳٫۰۳٪ "
                    "نقاط را علامت می‌زند) با IF (بودجهٔ ۱٪) مقایسه شد؛ یعنی بودجهٔ هشدار دو مدل "
                    "برابر نبود. اینجا آستانهٔ **همهٔ مدل‌ها** = صدک ۹۹ نمره‌های آموزش همان مدل است "
                    "(بودجهٔ برابر ≈۱٪؛ بدون برچسب آزمون). برای هر دو نسخهٔ IF این همان سیاست اصلی "
                    "پروژه است و پیش‌بینی‌ها دقیقاً بازتولید شدند؛ تنها نتیجهٔ جدید، Z-Score هم‌تراز است."
                )
                order = ["zscore_k3_reference", "zscore_matched", "if_raw", "if_full"]
                srows = []
                for k in order:
                    c = supp["configs"][k]
                    p = c["point"]
                    srows.append(
                        {
                            "پیکربندی": c["title_fa"],
                            "آستانه": f"{c['threshold_value']:.4f}",
                            "بودجهٔ آموزش": f"{100*c['train_flag_fraction']:.2f}٪",
                            "اعلام روی آزمون": f"{100*c['test_alarm_rate']:.2f}٪",
                            "Precision": f"{p['precision']:.3f}",
                            "Recall": f"{p['recall']:.3f}",
                            "F1": f"{p['f1']:.3f}",
                            "PR-AUC": f"{p['pr_auc']:.3f}",
                        }
                    )
                st.dataframe(pd.DataFrame(srows).set_index("پیکربندی"), use_container_width=True)
                for finding in supp["findings_fa"]:
                    rtl(f"- {finding}")
                supp_fig = ROOT / "results" / "figures" / "fig_eval_05_matched_threshold_comparison.png"
                if supp_fig.exists():
                    st.image(str(supp_fig), caption="آزمایش تکمیلی — مقایسه با بودجهٔ هشدار برابر روی آموزش")
                st.caption(
                    "منبع: `supplementary_comparison.py` → `results/metrics/supplementary_matched_threshold.json` "
                    "(تولیدشده از اجرای واقعی مدل‌های ذخیره‌شده)"
                )

        st.image(str(figs_dir / "fig_eval_04_anomaly_timeline_best_model.png"),
                 caption="خط زمانی کامل آزمون: پنجره‌های ناهنجاری واقعی در مقابل پیش‌بینی بهترین مدل")

# ================================================================== about
with tab_about:
    rtl(
        "### دربارهٔ این پروژه\n"
        "پروژهٔ درسی **داده‌کاوی** با موضوع تشخیص ناهنجاری در شاخص‌های عملکرد سرورها، "
        "روی موجودیت `machine-1-3` از مجموعه‌دادهٔ Server Machine Dataset (OmniAnomaly, KDD 2019).\n\n"
        "**روش‌شناسی:** درک داده ← EDA ← پیش‌پردازش (استانداردسازی فقط با آمار آموزش، پنجره‌های "
        "پس‌نگر) ← مدل‌سازی نظارت‌نشده (خط پایهٔ ۳-سیگما و دو نسخهٔ Isolation Forest با seed ثابت ۴۲ و "
        "آستانهٔ صدک ۹۹ِ آموزش) ← ارزیابی چندسطحی.\n\n"
        "**صورتحساب علمی:**\n"
        "- هیچ داده‌ای شبیه‌سازی یا جعل نشده؛ همهٔ اعداد داشبورد از اجرای واقعی دفترچه‌ها آمده‌اند.\n"
        "- برچسب‌های آزمون فقط و فقط در ارزیابی نهایی استفاده شده‌اند.\n"
        "- «ناهنجاری» به معنای خرابی آیندهٔ سرویس نیست.\n\n"
        "**ساختار پروژه:** دفترچه‌های `notebooks/01…05`، کد `src/`، مدل‌ها در `models/`، "
        "نتایج و نمودارها در `results/`، مستندات فارسی در `docs/`.\n\n"
        "**منابع:** Su et al., KDD 2019 (OmniAnomaly) · Liu et al., ICDM 2008 (Isolation Forest) · "
        "مخزن رسمی: github.com/NetManAIOps/OmniAnomaly"
    )
    if data["interp"] is not None:
        with st.expander("فایل تفسیر ناهنجاری‌ها (interpretation_label) — به‌روایت دادهٔ رسمی"):
            st.dataframe(
                data["interp"][["start", "end_exclusive", "length", "n_dims", "dim_names"]],
                use_container_width=True,
            )

st.markdown(
    "<div class='footer'>داشبورد آموزشی — همهٔ نتایج از اجرای واقعی پروژه · "
    "حالت آفلاین: فایل‌های محلی data/processed و results</div>",
    unsafe_allow_html=True,
)
