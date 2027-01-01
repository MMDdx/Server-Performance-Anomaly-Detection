#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py — داشبورد پایش هوشمند سرور (نسخهٔ ساده برای ارائهٔ دانشجویی)
=====================================================================

این داشبورد پروژهٔ درسی «تشخیص رفتار غیرعادی در شاخص‌های عملکرد سرور» را
با زبانی ساده نمایش می‌دهد — برای کسی که با اصطلاحات تخصصی داده‌کاوی
آشنایی زیادی ندارد.

ساختار داشبورد (۴ بخش):
    ۱) معرفی پروژه          — پروژه چیست، چه داده‌ای دارد و مهم‌ترین یافته‌ها
    ۲) مشاهدهٔ رفتار سرور   — تغییرات شاخص‌ها در طول زمان
    ۳) نتایج مدل‌های هوشمند — مدل‌ها چقدر خوب ناهنجاری را تشخیص می‌دهند
    ۴) دربارهٔ پروژه        — دیتاست، روش‌ها و محدودیت‌ها

**حالت نمایش آفلاین (پیش‌فرض):** داشبورد فقط از فایل‌های محلی می‌خواند —
کش دادهٔ پردازش‌شده در `data/processed/`، نتایج واقعی آزمایش‌ها در
`results/` و پیش‌بینی‌های ذخیره‌شدهٔ مدل‌ها. هیچ اتصال اینترنتی و هیچ فایل
خامی لازم نیست. همهٔ اعداد خروجی واقعی اجرای پروژه هستند؛ هیچ داده‌ای
شبیه‌سازی یا جعل نشده است. منطق مدل‌سازی و محاسبات دست‌نخورده مانده و
فقط نحوهٔ نمایش ساده‌تر شده است.

اجرا:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import json
import re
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
    page_title="داشبورد پایش هوشمند سرور",
    page_icon="🖥️",
    layout="wide",
)

# ------------------------------------------------------------------ palette
C_BG = "#0e1117"        # پس‌زمینهٔ صفحه
C_PANEL = "#161b22"     # پس‌زمینهٔ کارت‌ها
C_BORDER = "#30363d"    # حاشیهٔ کارت‌ها
C_TEXT = "#e6edf3"      # متن اصلی
C_MUTED = "#9da7b3"     # متن کم‌رنگ
C_BLUE = "#58a6ff"      # رفتار عادی
C_RED = "#f85149"       # ناهنجاری ثبت‌شده در دیتاست
C_AMBER = "#ffa657"     # تشخیص مدل
C_GREEN = "#3fb950"     # بهترین مدل / موفقیت
C_GOLD = "#d29922"      # Precision در نمودار


# ------------------------------------------------------------------ helpers
FA_DIGITS = str.maketrans("0123456789.,", "۰۱۲۳۴۵۶۷۸۹٫٬")


def fa(x, nd: int | None = None) -> str:
    """تبدیل عدد (یا رشتهٔ عددی) به ارقام فارسی با جداکنندهٔ هزارگان."""
    if isinstance(x, (int, np.integer)):
        s = f"{int(x):,}"
    elif isinstance(x, (float, np.floating)):
        s = f"{x:,.{nd if nd is not None else 3}f}"
    else:
        s = str(x)
    return s.translate(FA_DIGITS)


def rtl(text: str, muted: bool = False) -> None:
    """نمایش متن فارسی راست‌چین؛ از **پررنگ**، `کد` و ### عنوان پشتیبانی می‌کند."""
    html = text.replace("\n\n", "<br/><br/>").replace("\n", "<br/>")
    html = re.sub(r"### (.+?)(<br/>|$)", r"<h4>\1</h4>", html)
    html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html)
    html = re.sub(r"`(.+?)`", r"<code>\1</code>", html)
    cls = "rtl muted" if muted else "rtl"
    st.markdown(f'<div class="{cls}">{html}</div>', unsafe_allow_html=True)


def font_css() -> str:
    """فونت فارسی Vazirmatn را (در صورت وجود) داخل صفحه بارگذاری می‌کند.

    فونت به‌صورت base64 از فایل‌های محلی خوانده می‌شود؛ بنابراین داشبورد
    بدون اینترنت و روی هر سیستمی همین ظاهر را دارد. اگر فایل‌ها نبودند،
    از فونت‌های خود سیستم (Tahoma/Segoe UI در ویندوز) استفاده می‌شود.
    """
    css = ""
    fonts_dir = ROOT / "assets" / "fonts"
    for weight, fname in ((400, "Vazirmatn-Regular.woff2"), (700, "Vazirmatn-Bold.woff2")):
        path = fonts_dir / fname
        if path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            css += (
                f"@font-face {{ font-family:'Vazirmatn'; font-style:normal; "
                f"font-weight:{weight}; "
                f"src:url(data:font/woff2;base64,{b64}) format('woff2'); }}\n"
            )
    return css


st.markdown(
    "<style>\n"
    + font_css()
    + """
    html, body, [class*="css"], [class*="st-"], .stMarkdown, p, span, li, label,
    .stTabs [data-baseweb="tab"], [data-testid="stMetric"] {
      font-family: "Vazirmatn", "Segoe UI", Tahoma, "DejaVu Sans", sans-serif;
    }
    section[data-testid="stSidebar"] * { text-align: right; }
    .stTabs [data-baseweb="tab-list"] { flex-direction: row-reverse; gap: 4px; }
    .stTabs [data-baseweb="tab"] { font-size: 0.95rem; padding: 8px 16px; }
    .stTabs [aria-selected="true"] { color: #58a6ff !important; }
    div[data-testid="stDataFrame"] { direction: ltr; }
    [data-testid="stMetric"] { direction: rtl; }
    [data-testid="stMetricValue"] { color: #e6edf3; }

    .rtl { direction: rtl; text-align: right; color: #e6edf3;
           font-size: 1.0rem; line-height: 1.9; }
    .rtl h4 { color: #58a6ff; margin: 0.4em 0 0.2em; font-size: 1.05rem; }
    .rtl code { color: #ffa657; background: #21262d; padding: 1px 6px;
                border-radius: 6px; direction: ltr; display: inline-block; }
    .rtl.muted, .muted { color: #9da7b3; font-size: 0.88rem; }
    .footer { direction: rtl; text-align: center; color: #9da7b3;
              font-size: 0.8em; margin-top: 2em; }

    /* ---------- کارت‌های آماری ---------- */
    .kpi-grid { display: flex; flex-wrap: wrap; gap: 14px; margin: 10px 0 4px; }
    .kpi-card { flex: 1 1 200px; background: #161b22; border: 1px solid #30363d;
                border-radius: 14px; padding: 18px 20px 14px; direction: rtl;
                text-align: right; }
    .kpi-number { font-size: 2.1rem; font-weight: 700; color: #58a6ff;
                  line-height: 1.2; }
    .kpi-number.green { color: #3fb950; }
    .kpi-number.red { color: #f85149; }
    .kpi-number.gold { color: #d29922; }
    .kpi-title { font-size: 1.0rem; font-weight: 700; color: #e6edf3;
                 margin: 4px 0 6px; }
    .kpi-desc { font-size: 0.83rem; color: #9da7b3; line-height: 1.7; }

    /* ---------- جعبهٔ توضیح / هشدار ---------- */
    .note-box { background: #161b22; border: 1px solid #30363d;
                border-right: 4px solid #58a6ff; border-radius: 10px;
                padding: 12px 16px; direction: rtl; text-align: right;
                color: #e6edf3; font-size: 0.95rem; line-height: 1.9;
                margin: 8px 0; }
    .note-box.warn { border-right-color: #d29922; }
    .note-box.good { border-right-color: #3fb950; }

    /* ---------- راهنمای رنگ نمودار ---------- */
    .legend-row { display: flex; flex-wrap: wrap; gap: 18px; direction: rtl;
                  justify-content: center; margin: 6px 0 2px; }
    .legend-chip { display: flex; align-items: center; gap: 8px;
                   color: #e6edf3; font-size: 0.9rem; }
    .legend-dot { width: 14px; height: 14px; border-radius: 50%;
                  display: inline-block; flex: none; }

    /* ---------- کارت روش‌های مدل ---------- */
    .model-card { background: #161b22; border: 1px solid #30363d;
                  border-radius: 14px; padding: 16px 18px; direction: rtl;
                  text-align: right; height: 100%; }
    .model-card.best { border-color: #3fb950;
                       box-shadow: 0 0 0 1px #3fb950 inset; }
    .model-badge { display: inline-block; background: rgba(63,185,80,.15);
                   color: #3fb950; border: 1px solid #3fb950; border-radius: 20px;
                   font-size: 0.78rem; padding: 2px 12px; margin-right: 6px; }
    .model-name { font-size: 1.02rem; font-weight: 700; color: #e6edf3;
                  margin: 6px 0 8px; }
    .model-desc { font-size: 0.86rem; color: #9da7b3; line-height: 1.8;
                  margin-bottom: 10px; }
    .model-f1 { font-size: 1.9rem; font-weight: 700; line-height: 1.2; }
    .model-pr { font-size: 0.82rem; color: #9da7b3; margin-top: 4px; }

    /* ---------- پرسش و پاسخ بخش «درباره» ---------- */
    .qa { background: #161b22; border: 1px solid #30363d; border-radius: 12px;
          padding: 14px 18px; direction: rtl; text-align: right; margin: 10px 0; }
    .qa h4 { color: #58a6ff; margin: 0 0 8px; font-size: 1.0rem; }
    .qa p { color: #e6edf3; font-size: 0.92rem; line-height: 1.9; margin: 0; }
    .qa .muted { color: #9da7b3; }
    """
    ,
    unsafe_allow_html=True,
)


def kpi_cards(items: list[dict]) -> None:
    """چهار کارت آماری بالای صفحهٔ معرفی."""
    cards = "".join(
        f'<div class="kpi-card">'
        f'<div class="kpi-number {it.get("color", "")}">{it["value"]}</div>'
        f'<div class="kpi-title">{it["title"]}</div>'
        f'<div class="kpi-desc">{it["desc"]}</div></div>'
        for it in items
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def legend_chips(pairs: list[tuple[str, str]]) -> None:
    chips = "".join(
        f'<span class="legend-chip">'
        f'<span class="legend-dot" style="background:{color}"></span>{label}</span>'
        for color, label in pairs
    )
    st.markdown(f'<div class="legend-row">{chips}</div>', unsafe_allow_html=True)


def dark_axes(fig, ax) -> None:
    """ظاهر تیرهٔ نمودارها — هماهنگ با تم داشبورد."""
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_PANEL)
    ax.tick_params(colors=C_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(C_BORDER)
    ax.grid(True, color="#21262d", linewidth=0.6)
    ax.set_axisbelow(True)


def style_legend(ax) -> None:
    leg = ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    leg.get_frame().set_facecolor(C_PANEL)
    leg.get_frame().set_edgecolor(C_BORDER)
    for text in leg.get_texts():
        text.set_color(C_TEXT)


# ------------------------------------------------------------------ data loading (بدون تغییر نسبت به نسخهٔ قبلی)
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

    manifest = {}
    manifest_path = metrics_dir / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    return {
        "train": train,
        "test": test,
        "pred": pred,
        "metrics": model_metrics,
        "config": config,
        "interp": interp,
        "manifest": manifest,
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
MANIFEST = data["manifest"]

from src.data_loader import METRIC_GROUPS, METRIC_DESCRIPTIONS, METRIC_NAMES  # noqa: E402
from src.evaluation import event_segments  # noqa: E402

TRUE_EVENTS = event_segments(labels.to_numpy() == 1)
BEST_MODEL = (
    max(METRICS_JSON, key=lambda k: METRICS_JSON[k]["point"]["f1"])
    if METRICS_JSON
    else None
)

# روش‌های اصلی پروژه — کلید = نام فایل نتایج
MODELS = [
    {
        "key": "zscore_baseline",
        "name": "روش آماری Z-Score",
        "chart": "Z-Score",
        "desc": (
            "ساده‌ترین روش: برای هر شاخص، محدودهٔ عادی را از دادهٔ آموزش "
            "می‌سازد (میانگین ± ۳ انحراف معیار) و هر مقدار خارج از این محدوده "
            "را غیرعادی علامت می‌زند."
        ),
    },
    {
        "key": "if_raw",
        "name": "الگوریتم Isolation Forest",
        "chart": "Isolation Forest (raw)",
        "desc": (
            "الگوریتمی برای پیدا کردن نقاط متفاوت: نقاطی که با چند تقسیم‌بندی "
            "ساده از بقیهٔ داده‌ها جدا (ایزوله) شوند، مشکوک‌ترند. این مدل "
            "«نظارت‌نشده» است؛ یعنی برای یادگیری به برچسب ناهنجاری نیاز ندارد."
        ),
    },
    {
        "key": "if_full",
        "name": "Isolation Forest + ویژگی‌های زمانی",
        "chart": "Isolation Forest (+time)",
        "desc": (
            "همان الگوریتم قبلی، اما علاوه بر مقادیر لحظه‌ای، از اطلاعات "
            "تغییرات گذشتهٔ هر شاخص (میانگین و پراکندگی ۱۰ دقیقهٔ اخیر و تغییر "
            "نسبت به دقیقهٔ قبل) هم استفاده می‌کند. به این کار «استخراج اطلاعات "
            "مفیدتر از داده‌های اولیه» (Feature Engineering) می‌گویند."
        ),
    },
]

# نام ستون پیش‌بینی هر روش در فایل parquet
MODEL_COL = {
    "zscore_baseline": "zscore_pred",
    "if_raw": "if_raw_pred",
    "if_full": "if_full_pred",
}

GROUPS_FA = {
    "CPU / system load": "پردازنده و بار سیستم",
    "Memory": "حافظه",
    "Disk I/O": "دیسک",
    "Swap activity": "تبادل حافظه و دیسک (Swap)",
    "Network interface (eth1)": "کارت شبکه",
    "TCP": "شبکه — TCP",
    "UDP": "شبکه — UDP",
}


def metric_label(m: str) -> str:
    """برچسب فارسی خوانا برای انتخاب شاخص در بخش دوم."""
    group_fa = GROUPS_FA.get(
        next((g for g, ms in METRIC_GROUPS.items() if m in ms), ""), m
    )
    desc = METRIC_DESCRIPTIONS.get(m, "")
    if "عدم قطعیت: بله" in desc or not desc:
        return f"{group_fa} — شاخص {m} (معنای دقیق در منبع مستند نشده)"
    short = re.split(r"[؛(]", desc)[0].strip()
    return f"{group_fa} — {short} ({m})"


# ================================================================== sidebar
with st.sidebar:
    st.markdown("## 🖥️ داشبورد پایش هوشمند سرور")
    st.caption("پروژهٔ درسی داده‌کاوی — تشخیص رفتار غیرعادی سرور")

    st.success(
        "🟢 حالت آفلاین فعال است\n\n"
        "همهٔ داده‌ها و نتایج از فایل‌های محلی و **واقعی** پروژه خوانده "
        "می‌شوند؛ هیچ داده‌ای شبیه‌سازی نشده است."
    )

    st.markdown(
        "**راهنما:** چهار بخش داشبورد را به‌ترتیب از راست مرور کنید:\n"
        "۱. معرفی پروژه\n۲. مشاهدهٔ رفتار سرور\n"
        "۳. نتایج مدل‌های هوشمند\n۴. دربارهٔ پروژه"
    )

    st.markdown("---")
    st.caption("برای ارائه به استاد و هم‌کلاسی‌ها · حالت آفلاین کامل")

# ================================================================== tabs
tab_intro, tab_series, tab_models, tab_about = st.tabs(
    [
        "🏠 معرفی پروژه",
        "📈 مشاهدهٔ رفتار سرور",
        "🤖 نتایج مدل‌های هوشمند",
        "ℹ️ دربارهٔ پروژه",
    ]
)

# ================================================================== ۱) معرفی
with tab_intro:
    st.markdown(
        "<h1 style='text-align: right; color: #e6edf3;'>🖥️ داشبورد پایش هوشمند سرور</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='note-box'>"
        "این پروژه رفتار یک سرور را با استفاده از داده‌های عملکردی بررسی می‌کند. "
        "هدف آن شناسایی رفتارهای غیرعادی با کمک روش‌های آماری و یادگیری ماشین است. "
        "داده‌های استفاده‌شده از مجموعه‌دادهٔ <b>واقعی</b> و عمومی "
        "<b>Server Machine Dataset (SMD)</b> هستند — دادهٔ واقعی یک سرور "
        "(machine-1-3) که هر دقیقه یک‌بار پایش شده است."
        "</div>",
        unsafe_allow_html=True,
    )

    ev_len_max = max((e - s + 1 for s, e in TRUE_EVENTS), default=0)
    ev_len_min = min((e - s + 1 for s, e in TRUE_EVENTS), default=0)
    n_days = (len(train) + len(test)) / 1440

    kpi_cards(
        [
            {
                "value": fa(len(METRIC_NAMES)),
                "title": "شاخص‌های بررسی‌شده",
                "desc": "هر دقیقه، ۳۸ شاخص مختلف سرور (پردازنده، حافظه، دیسک، شبکه و…) ضبط شده است.",
            },
            {
                "value": fa(len(train) + len(test)),
                "title": "تعداد کل نقاط داده",
                "desc": f"هر نقطه یک دقیقه از کارکرد سرور است — در مجموع حدود {fa(round(n_days))} روز دادهٔ پیوسته.",
            },
            {
                "value": fa(int(labels.sum())),
                "title": "نقاط ناهنجار در دادهٔ آزمون",
                "color": "red",
                "desc": "دقیقه‌هایی که در دادهٔ آزمون به‌عنوان رفتار غیرعادی برچسب خورده‌اند (سهم: "
                + fa(100 * labels.mean(), 2)
                + "٪).",
            },
            {
                "value": fa(len(TRUE_EVENTS)),
                "title": "بازه‌های پیوستهٔ ناهنجاری",
                "color": "gold",
                "desc": f"این نقاط در {fa(len(TRUE_EVENTS))} بازهٔ پشت‌سرهم قرار گرفته‌اند (طول بازه‌ها از "
                f"{fa(ev_len_min)} تا {fa(ev_len_max)} دقیقه).",
            },
        ]
    )

    st.markdown(
        "<div class='note-box warn'>"
        "<b>«ناهنجاری» یعنی چه؟</b> یعنی دقیقه‌ای که رفتار سرور به‌طور معناداری "
        "با الگوی همیشگی‌اش فرق دارد — مثلاً مصرف پردازنده یا دیسک ناگهان از "
        "محدودهٔ عادی خارج می‌شود. <b>ناهنجاری لزوماً به معنای خرابی قطعی سرور "
        "نیست</b>؛ فقط یک علامت هشدار است که ارزش بررسی دارد."
        "</div>",
        unsafe_allow_html=True,
    )

    best_name_intro = next(
        (m["name"] for m in MODELS if m["key"] == BEST_MODEL), "—"
    )
    best_point = METRICS_JSON[BEST_MODEL]["point"]
    st.markdown(
        "<div class='note-box good'>"
        "<b>مهم‌ترین یافتهٔ پروژه:</b> بهترین روش، " + best_name_intro + " با "
        "امتیاز F1 = " + fa(best_point["f1"]) + " بود — دو روش دیگر به‌ترتیب "
        "F1 = " + fa(METRICS_JSON["if_raw"]["point"]["f1"]) + " و "
        "F1 = " + fa(METRICS_JSON["zscore_baseline"]["point"]["f1"])
        + " گرفتند. یعنی <b>با استفاده از اطلاعات مربوط به تغییرات گذشته، مدل "
        "توانسته است ناهنجاری‌ها را بهتر شناسایی کند.</b> جزئیات در بخش سوم."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='note-box warn'>"
        "<b>نکتهٔ مهم:</b> عدد "
        + fa(int(labels.sum()))
        + " تعداد <b>برچسب‌های واقعی ناهنجاری</b> در مجموعهٔ آزمون است — "
        "<b>نه تعداد مواردی که مدل‌ها تشخیص داده‌اند</b>. برچسب‌ها فقط برای "
        "ارزیابی کیفیت مدل‌ها استفاده می‌شوند، نه برای آموزش آن‌ها."
        "</div>",
        unsafe_allow_html=True,
    )

    rtl(
        "### این داشبورد چه چیزی نشان می‌دهد؟\n"
        "**بخش دوم — مشاهدهٔ رفتار سرور:** مقدار شاخص‌های سرور را در طول زمان "
        "ببینید و نقاط غیرعادی ثبت‌شده را روی نمودار مشاهده کنید.\n"
        "**بخش سوم — نتایج مدل‌های هوشمند:** ببینید سه روش تحلیل، چقدر توانسته‌اند "
        "ناهنجاری‌ها را درست تشخیص دهند و کدام‌یک بهتر عمل کرده است.\n"
        "**بخش چهارم — دربارهٔ پروژه:** با مجموعه‌داده، دلیل انتخاب روش‌ها و "
        "محدودیت‌های آزمایش آشنا شوید."
    )

# ================================================================== ۲) رفتار سرور
with tab_series:
    st.markdown(
        "<h2 style='text-align: right; color: #e6edf3;'>مشاهدهٔ رفتار سرور</h2>",
        unsafe_allow_html=True,
    )
    rtl(
        "این نمودار نشان می‌دهد مقدار یک شاخص از سرور در طول زمان چگونه تغییر "
        "کرده است. نقاط مشخص‌شده نشان‌دهندهٔ رفتارهایی هستند که در دادهٔ آزمون "
        "به‌عنوان ناهنجاری ثبت شده‌اند."
    )

    # --- انتخاب‌ها: یک شاخص + یک بازهٔ زمانی (ساده)
    c1, c2 = st.columns([2, 3])
    with c1:
        metric = st.selectbox(
            "یک شاخص را برای مشاهده انتخاب کنید:",
            options=list(test_metrics_df.columns),
            format_func=metric_label,
            index=list(test_metrics_df.columns).index("disk_u"),
        )
    with c2:
        span = st.select_slider(
            "بازهٔ نمایش (دقیقه از شروع دادهٔ آزمون):",
            options=range(0, len(test), 50),
            value=(16900, 18100),
        )

    show_model = st.toggle(
        "نمایش تشخیص‌های بهترین مدل روی همین نمودار",
        value=True,
        help="علامت‌های نارنجی، مواردی هستند که مدل هوشمند (بهترین مدل پروژه) غیرعادی تشخیص داده است.",
    )

    w_start, w_end = int(span[0]), int(span[1])
    sl = slice(w_start, w_end + 1)
    x = test_metrics_df.index[sl]
    y = test_metrics_df[metric].values[sl]
    lab_w = labels.values[sl]

    fig, ax = plt.subplots(figsize=(11.5, 4.4), constrained_layout=True)
    dark_axes(fig, ax)
    ax.plot(x, y, linewidth=1.0, color=C_BLUE, label="normal behaviour")
    mask_true = lab_w == 1
    if mask_true.any():
        ax.fill_between(
            x, *ax.get_ylim(), where=mask_true, color=C_RED, alpha=0.13, linewidth=0
        )
        ax.scatter(
            x[mask_true], y[mask_true], s=16, color=C_RED, zorder=5,
            label="labelled anomaly (dataset)",
        )
    if show_model:
        pred_w = pred[MODEL_COL["if_full"]].values[sl]
        pred_idx = np.flatnonzero(pred_w == 1) + w_start
        if len(pred_idx):
            y_rng = np.ptp(ax.get_ylim()) or 1.0
            y_base = ax.get_ylim()[0] + 0.04 * y_rng
            ax.plot(
                pred_idx, np.full(len(pred_idx), y_base), "|",
                color=C_AMBER, markersize=12, markeredgewidth=2.0,
                label="model detection (best model)",
            )
    ax.set_xlabel("time (minute)", fontsize=9, color=C_TEXT)
    ax.set_ylabel(metric, fontsize=9, color=C_TEXT)
    style_legend(ax)
    st.pyplot(fig)

    # راهنمای رنگ فارسی — سه مفهوم کاملاً مجزا
    legend_chips(
        [
            (C_BLUE, "رفتار عادی"),
            (C_RED, "ناهنجاری ثبت‌شده در دیتاست"),
            (C_AMBER, "ناهنجاری تشخیص‌داده‌شده توسط مدل"),
        ]
    )

    # آمار کوچک همین بازه
    n_true_w = int(lab_w.sum())
    if show_model:
        n_pred_w = int((pred[MODEL_COL["if_full"]].values[sl] == 1).sum())
        st.markdown(
            "<div class='note-box'>در بازهٔ انتخابی، "
            f"<b>{fa(n_true_w)}</b> دقیقه در دیتاست به‌عنوان ناهنجاری ثبت شده و "
            f"مدل <b>{fa(n_pred_w)}</b> مورد را غیرعادی تشخیص داده است.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='note-box'>در بازهٔ انتخابی، "
            f"<b>{fa(n_true_w)}</b> دقیقه در دیتاست به‌عنوان ناهنجاری ثبت شده است.</div>",
            unsafe_allow_html=True,
        )

    rtl(
        "**نکته:** ناحیهٔ پیش‌فرض نمودار روی یکی از بلندترین رویدادهای ناهنجاری "
        "تنظیم شده است. با جابه‌جا کردن دستگیرهٔ «بازهٔ نمایش» می‌توانید بقیهٔ "
        "داده را ببینید؛ خط آبی همیشه رفتار عادی سرور است.",
        muted=True,
    )

# ================================================================== ۳) نتایج مدل
with tab_models:
    st.markdown(
        "<h2 style='text-align: right; color: #e6edf3;'>نتایج مدل‌های هوشمند</h2>",
        unsafe_allow_html=True,
    )
    rtl(
        "سه روش اصلی پروژه روی **همان دادهٔ واقعی** آزموده شده‌اند: مدل هر دقیقهٔ "
        "دادهٔ آزمون را «عادی» یا «غیرعادی» اعلام می‌کند و در پایان با برچسب‌های "
        "واقعی دیتاست مقایسه می‌شوند. اعداد زیر از فایل‌های نتایج پروژه خوانده "
        "می‌شوند و هیچ تغییری در آن‌ها داده نشده است."
    )

    # --- سه کارت روش
    cards_html = ""
    for m in MODELS:
        p = METRICS_JSON.get(m["key"], {}).get("point", {})
        f1 = p.get("f1", 0.0)
        best = m["key"] == BEST_MODEL
        cards_html += (
            f'<div class="model-card{" best" if best else ""}">'
            + ('<span class="model-badge">✅ بهترین نتیجه در این آزمایش</span>' if best else "")
            + f'<div class="model-name">{m["name"]}</div>'
            f'<div class="model-desc">{m["desc"]}</div>'
            f'<div class="model-f1" style="color:{"#3fb950" if best else "#58a6ff"}">F1 = {fa(f1)}</div>'
            f'<div class="model-pr">دقت هشدار: {fa(p.get("precision", 0))} · میزان کشف: {fa(p.get("recall", 0))}</div>'
            "</div>"
        )
    st.markdown(
        f'<div class="kpi-grid">{cards_html}</div>', unsafe_allow_html=True
    )

    # --- نمودار مقایسه
    fig, ax = plt.subplots(figsize=(10.5, 4.2), constrained_layout=True)
    dark_axes(fig, ax)
    labels_chart = ["Precision", "Recall", "F1"]
    colors = [C_GOLD, C_BLUE, C_GREEN]
    x_pos = np.arange(len(MODELS))
    width = 0.24
    for i, (lname, col) in enumerate(zip(labels_chart, colors)):
        vals = [METRICS_JSON[m["key"]]["point"][lname.lower()] for m in MODELS]
        bars = ax.bar(
            x_pos + (1 - i) * width, vals, width * 0.92, color=col, label=lname
        )
        ax.bar_label(
            bars, fmt="%.3f", fontsize=8, color=C_TEXT, padding=2,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m["chart"] for m in MODELS], fontsize=9, color=C_TEXT)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("score", fontsize=9, color=C_TEXT)
    style_legend(ax)
    st.pyplot(fig)
    st.markdown(
        "<div class='rtl muted' style='text-align:center;'>مقایسهٔ سه روش روی دادهٔ آزمون — اعداد واقعی فایل‌های نتایج</div>",
        unsafe_allow_html=True,
    )

    best_name = next((m["name"] for m in MODELS if m["key"] == BEST_MODEL), "")
    best_f1 = METRICS_JSON[BEST_MODEL]["point"]["f1"] if BEST_MODEL else 0
    st.markdown(
        "<div class='note-box good'><b>بهترین مدل این آزمایش:</b> "
        f"{best_name} با F1 = {fa(best_f1)}. با استفاده از اطلاعات مربوط به "
        "تغییرات گذشته، مدل توانسته است ناهنجاری‌ها را بهتر شناسایی کند."
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='note-box warn'>این نتیجه مربوط به همین آزمایش روی همین "
        "سرور است؛ ادعا نمی‌کند که این الگوریتم در همهٔ شرایط و همهٔ داده‌ها "
        "بهترین باشد.</div>",
        unsafe_allow_html=True,
    )

    # --- تفکیک سادهٔ هشدارهای بهترین مدل (درست / اشتباه / از‌دست‌رفته)
    bp = METRICS_JSON[BEST_MODEL]["point"]
    n_alerts = bp["n_true_positives"] + bp["n_false_positives"]
    alert_cards = (
        f'<div class="kpi-card">'
        f'<div class="kpi-number">{fa(n_alerts)}</div>'
        f'<div class="kpi-title">کل هشدارهای بهترین مدل</div>'
        f'<div class="kpi-desc">دقیقه‌هایی که مدل «غیرعادی» اعلام کرد — '
        f'این تصمیم مدل است، نه برچسب دیتاست.</div></div>'
        f'<div class="kpi-card">'
        f'<div class="kpi-number green">{fa(bp["n_true_positives"])}</div>'
        f'<div class="kpi-title">تشخیص درست</div>'
        f'<div class="kpi-desc">هشدارهایی که واقعاً ناهنجار بودند — '
        f'هم‌زمان با برچسب واقعی دیتاست.</div></div>'
        f'<div class="kpi-card">'
        f'<div class="kpi-number red">{fa(bp["n_false_positives"])}</div>'
        f'<div class="kpi-title">هشدار اشتباه (هشدار بی‌دلیل)</div>'
        f'<div class="kpi-desc">دقیقه‌های عادی که مدل به‌اشتباه غیرعادی اعلام کرد '
        f'(False Positive).</div></div>'
        f'<div class="kpi-card">'
        f'<div class="kpi-number gold">{fa(bp["n_false_negatives"])}</div>'
        f'<div class="kpi-title">ناهنجاری از‌دست‌رفته</div>'
        f'<div class="kpi-desc">از {fa(int(labels.sum()))} دقیقهٔ واقعاً ناهنجار، '
        f'مدل این‌ها را عادی اعلام کرد و ندید.</div></div>'
    )
    st.markdown(
        "<div class='rtl' style='margin-top:6px;'>"
        "<h4>هشدارهای بهترین مدل چگونه بود؟ (تفکیک کامل)</h4></div>",
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="kpi-grid">{alert_cards}</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='rtl muted' style='text-align:right;'>"
        "برای هر مدل، مجموع «تشخیص درست + هشدار اشتباه» برابر است با کل هشدارهای "
        "آن مدل؛ و مجموع «تشخیص درست + ناهنجاری از‌دست‌رفته» برابر است با ۸۱۷ "
        "ناهنجاری واقعی دیتاست.</div>",
        unsafe_allow_html=True,
    )

    # --- معیارها به زبان ساده
    rtl(
        "### معیارها به زبان ساده\n"
        "**دقت هشدار (Precision):** از تمام مواردی که مدل ناهنجار اعلام کرده، "
        "چه تعداد واقعاً ناهنجار بوده‌اند؟ (هشدارِ اشتباه = False Positive، یعنی "
        "هشداری که اشتباهاً صادر شده است)\n"
        "**میزان کشف (Recall):** از تمام ناهنجاری‌های واقعی، مدل چه تعداد را "
        "پیدا کرده است؟\n"
        "**F1-score:** معیاری برای ارزیابی تعادل بین دقت هشدار و میزان کشف."
    )

    # --- جزئیات فنی بیشتر (بسته‌شده)
    with st.expander("🔧 جزئیات فنی بیشتر (برای علاقه‌مندان)"):
        rtl(
            "**معیار اصلی این پروژه، معیارهای نقطه‌ای است** — یعنی هر دقیقهٔ "
            "آزمون یک تصمیم عادی/غیرعادی است. معیارهای رویدادی و Point-Adjusted "
            "مکمل‌اند و همیشه جداگانه گزارش می‌شوند."
        )
        rows = []
        for m in MODELS:
            k = m["key"]
            mm = METRICS_JSON[k]
            p, e, pa = mm["point"], mm["event"], mm["point_adjusted"]
            rows.append(
                {
                    "مدل": m["name"],
                    "Precision": f"{p['precision']:.3f}",
                    "Recall": f"{p['recall']:.3f}",
                    "F1": f"{p['f1']:.3f}",
                    "PR-AUC": f"{p['pr_auc']:.3f}",
                    "ROC-AUC": f"{p['roc_auc']:.3f}",
                    "TP": f"{p['n_true_positives']:,}",
                    "FP": f"{p['n_false_positives']:,}",
                    "FN": f"{p['n_false_negatives']:,}",
                    "رویداد شناسایی‌شده": f"{e['n_detected_true_events']}/{e['n_true_events']}",
                    "Point-Adjusted F1 (مکمل)": f"{pa['point_adjusted_f1']:.3f}",
                }
            )
        st.dataframe(pd.DataFrame(rows).set_index("مدل"), use_container_width=True)
        st.caption(
            "Point-Adjusted پروتکل خوش‌بینانهٔ ادبیات SMD است و فقط برای مقایسه با "
            "مقالات گزارش می‌شود — معیار اصلی، اعداد نقطه‌ای است."
        )

        rtl(
            "### تعریف پروتکل‌های ارزیابی\n"
            "**معیار نقطه‌ای (اصلی):** هر دقیقهٔ آزمون یک تصمیم است؛ سخت‌گیرانه‌ترین "
            "و منصفانه‌ترین معیار.\n"
            "**معیار رویدادی (مکمل):** هر بازهٔ پیوستهٔ ناهنجاری یک «رویداد» است؛ "
            "رویداد شناسایی‌شده یعنی دست‌کم یک دقیقهٔ آن توسط مدل اعلام شده باشد.\n"
            "**Point-Adjusted (فقط برای مقایسه با مقالات):** اگر یک نقطه از یک "
            "رویداد شناسایی شود، کل رویداد شناسایی‌شده شمرده می‌شود — ذاتاً "
            "خوش‌بینانه و مبنای هیچ ادعایی در این پروژه نیست."
        )

        rtl("### وضعیت شناسایی ۱۲ رویداد واقعی توسط مدل‌ها")
        ev_rows = []
        for s, e in TRUE_EVENTS:
            row = {"رویداد": f"{s}–{e}", "طول (دقیقه)": e - s + 1}
            for m in MODELS:
                cname = MODEL_COL[m["key"]]
                row[m["name"]] = (
                    "شناسایی شد" if pred[cname].values[s : e + 1].any() else "از دست رفت"
                )
            ev_rows.append(row)
        st.dataframe(pd.DataFrame(ev_rows), use_container_width=True)

        figs_dir = ROOT / "results" / "figures"
        c1, c2 = st.columns(2)
        with c1:
            st.image(
                str(figs_dir / "fig_eval_01_confusion_matrices.png"),
                caption="ماتریس‌های درهم‌ریختگی (معیار نقطه‌ای)",
            )
        with c2:
            st.image(
                str(figs_dir / "fig_eval_02_pr_and_roc_curves.png"),
                caption="منحنی‌های Precision-Recall و ROC",
            )

        supp_path = ROOT / "results" / "metrics" / "supplementary_matched_threshold.json"
        if supp_path.exists():
            supp = json.loads(supp_path.read_text(encoding="utf-8"))
            rtl(
                "### آزمایش تکمیلی: مقایسه با بودجهٔ هشدار برابر\n"
                "**برچسب: تکمیلی (SUPPLEMENTARY)** — در آزمایش اصلی، Z-Score با "
                "قاعدهٔ کلاسیک ۳-سیگما (که حدود ۳٪ نقاط آموزش را علامت می‌زند) با "
                "IF (بودجهٔ ۱٪) مقایسه می‌شد. این آزمایش همان مقایسه را با "
                "**بودجهٔ برابر (۱٪)** تکرار می‌کند تا نشان دهد برتری IF محصول "
                "تفاوت آستانه نیست. آزمایش‌های اصلی دست‌نخورده باقی مانده‌اند."
            )
            order = ["zscore_k3_reference", "zscore_matched", "if_raw", "if_full"]
            srows = []
            for k in order:
                c = supp["configs"][k]
                p = c["point"]
                srows.append(
                    {
                        "پیکربندی": c["title_fa"],
                        "Precision": f"{p['precision']:.3f}",
                        "Recall": f"{p['recall']:.3f}",
                        "F1": f"{p['f1']:.3f}",
                        "PR-AUC": f"{p['pr_auc']:.3f}",
                    }
                )
            st.dataframe(
                pd.DataFrame(srows).set_index("پیکربندی"), use_container_width=True
            )
            for finding in supp["findings_fa"]:
                rtl(f"- {finding}")
            supp_fig = (
                ROOT / "results" / "figures" / "fig_eval_05_matched_threshold_comparison.png"
            )
            if supp_fig.exists():
                st.image(str(supp_fig), caption="آزمایش تکمیلی — بودجهٔ هشدار برابر")

        st.image(
            str(figs_dir / "fig_eval_04_anomaly_timeline_best_model.png"),
            caption="خط زمانی کامل آزمون: بازه‌های ناهنجاری واقعی در مقابل تشخیص بهترین مدل",
        )

# ================================================================== ۴) دربارهٔ پروژه
with tab_about:
    st.markdown(
        "<h2 style='text-align: right; color: #e6edf3;'>دربارهٔ پروژه</h2>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='qa'><h4>دیتاست SMD چیست؟</h4><p>"
        "Server Machine Dataset (SMD) مجموعه‌دادهٔ عمومی و <b>واقعی</b> است که در "
        "کنفرانس علمی KDD سال ۲۰۱۹ منتشر شد. این داده از پایش سرورهای واقعی یک "
        "شرکت اینترنتی جمع‌آوری شده و شامل شاخص‌های عملکردی مانند پردازنده، "
        "حافظه، دیسک و شبکه است. برای هر دقیقه ۳۸ مقدار ثبت شده و فقط برای بخش "
        "آزمون، کارشناسان بازه‌های ناهنجاری را برچسب زده‌اند."
        "</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='qa'><h4>چرا فقط یک ماشین انتخاب شده است؟</h4><p>"
        "این یک پروژهٔ درسی است و روی یک سرور (<code>machine-1-3</code>) به‌صورت "
        "عمیق تحلیل شده تا همهٔ مراحل قابل توضیح و قابل بازتولید باشد. نتیجهٔ این "
        "آزمایش را نمی‌توان بدون آزمون مجدد به سرورهای دیگر تعمیم داد — این "
        "محدودیت به‌صورت صریح ثبت شده است."
        "</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='qa'><h4>داده‌ها از چه شاخص‌هایی تشکیل شده‌اند؟</h4><p>"
        + " · ".join(
            f"{g_fa} ({fa(len(ms))} شاخص)"
            for (g, ms), g_fa in zip(METRIC_GROUPS.items(), GROUPS_FA.values())
        )
        + "</p><p class='muted'>فهرست کامل ۳۸ شاخص با توضیح هر کدام در «جزئیات "
        "فنی پیشرفته» پایین همین بخش آمده است.</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='qa'><h4>چرا از Isolation Forest استفاده شده است؟</h4><p>"
        "چون برای دادهٔ آموزش برچسب ناهنجاری وجود ندارد، مدل‌ها باید "
        "<b>نظارت‌نشده</b> باشند (یعنی بدون معلم و بدون برچسب یاد بگیرند). "
        "Isolation Forest سریع است، برای داده‌های جدولی مناسب است و نحوهٔ کارش "
        "برای ارائهٔ کلاسی قابل توضیح است. یک روش آماری ساده (Z-Score) هم به‌عنوان "
        "خط پایه اجرا شد تا مشخص شود یادگیری ماشین چه افزوده‌ای دارد."
        "</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='qa'><h4>محدودیت‌های این آزمایش چیست؟</h4><p>"
        "• آزمایش فقط روی <b>یک سرور</b> انجام شده و به سرورهای دیگر تعمیم ندارد.<br>"
        "• نام ۳۸ شاخص از مستندات جامعهٔ کاربری مجموعه‌داده آمده و <b>تأیید رسمی "
        "ندارد</b>؛ مرجع قطعی هر شاخص، شمارهٔ ستون آن در فایل خام است.<br>"
        "• «ناهنجاری» به معنای خرابی قطعی سرور نیست؛ فقط رفتار غیرعادی است.<br>"
        "• تشخیص ناهنجاری با پیش‌بینی خرابی آینده متفاوت است — این پروژه خرابی "
        "آینده را پیش‌بینی نمی‌کند.<br>"
        "• مقادیر داده از قبل به بازهٔ ۰ تا ۱ تبدیل شده‌اند و مُهر زمانی واقعی "
        "ندارند (اندیس‌ها «دقیقهٔ نسبی» هستند).<br>"
        "• با مدل‌های عمیق (مانند شبکه‌های عصبی بازگشتی) مقایسه نشده است."
        "</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='note-box good'><b>صداقت علمی:</b> داده‌های پروژه واقعی‌اند؛ "
        "هیچ عددی تغییر نکرده یا جعل نشده است؛ برچسب‌های آزمون فقط و فقط در "
        "ارزیابی نهایی استفاده شده‌اند؛ و همهٔ نتایج با اجرای مجدد کد قابل "
        "بازتولید هستند.</div>",
        unsafe_allow_html=True,
    )

    # --- جزئیات فنی پیشرفته (بسته‌شده)
    with st.expander("⚙️ جزئیات فنی پیشرفته (تنظیمات، شناسه‌ها و فهرست کامل شاخص‌ها)"):
        if CONFIG:
            rtl(
                "### پیکربندی آزمایش‌ها\n"
                "Threshold (آستانهٔ تصمیم) یعنی حدی که مدل برای تصمیم‌گیری استفاده می‌کند: "
                "نمرهٔ هر دقیقه با این حد مقایسه می‌شود و در صورت عبور از آن، هشدار صادر می‌شود.\n"
                f"- تصادفی بودن کنترل‌شده (Random Seed): `{CONFIG.get('random_state', 42)}`\n"
                f"- خط پایهٔ Z-Score: قاعدهٔ کلاسیک ۳-سیگما (`k=3`) روی شاخص‌های استانداردشده\n"
                f"- آستانهٔ تصمیم (Threshold) Isolation Forest خام: `{CONFIG.get('if_raw', {}).get('threshold', '—')}`\n"
                f"- آستانهٔ تصمیم Isolation Forest کامل: `{CONFIG.get('if_full', {}).get('threshold', '—')}`\n"
                "- سیاست آستانه: صدک ۹۹ِ نمره‌های **آموزش** همان مدل (بدون استفاده از برچسب آزمون)\n"
                "- پارامترهای IF: `n_estimators=200`, `max_samples=256`, `contamination=0.01`"
            )

        if MANIFEST:
            rtl("### شناسهٔ فایل‌ها (SHA-256 — ۱۶ کاراکتر اول)")
            mrows = [
                {"فایل": name, "SHA-256": meta["sha256_16"], "حجم (بایت)": f"{meta['bytes']:,}"}
                for name, meta in MANIFEST.get("artifacts", {}).items()
            ]
            mrows.append(
                {
                    "فایل": "seed / نسخه‌ها",
                    "SHA-256": f"seed={MANIFEST.get('seed', 42)}",
                    "حجم (بایت)": (
                        f"python {MANIFEST.get('versions', {}).get('python', '—')} · "
                        f"scikit-learn {MANIFEST.get('versions', {}).get('scikit-learn', '—')}"
                    ),
                }
            )
            st.dataframe(pd.DataFrame(mrows), use_container_width=True)

        rtl(
            "### فهرست کامل ۳۸ شاخص\n"
            "نام شاخص‌ها از پاسخ منتشرشدهٔ نویسندهٔ مجموعه‌داده (بازتولید در "
            "مستندات جامعهٔ کاربری) گرفته شده و **تأیید رسمی ندارد**؛ ستون "
            "«اندیس ستون» مرجع قطعی هر شاخص در فایل خام است."
        )
        rows = []
        for group, metrics in METRIC_GROUPS.items():
            for m in metrics:
                note = METRIC_DESCRIPTIONS.get(m, "")
                uncertain = "بله — اندیس ملاک" if "عدم قطعیت: بله" in note else "—"
                rows.append(
                    {
                        "اندیس ستون (فایل خام)": METRIC_NAMES.index(m),
                        "شاخص": m,
                        "گروه": GROUPS_FA.get(group, group),
                        "توضیح": note,
                        "عدم قطعیت معنا": uncertain,
                    }
                )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=400)

        rtl(
            "### محدودیت‌های مستندشدهٔ متادیتای داده\n"
            "۱. فایل‌های خام SMD بدون سطر عنوان منتشر شده‌اند؛ نام شاخص‌ها "
            "«برچسب‌های حداکثر تلاش» هستند.\n"
            "۲. مقادیر از قبل به بازهٔ [۰،۱] نرمال شده‌اند؛ واحدهای فیزیکی اصلی موجود نیستند.\n"
            "۳. فایل‌ها فاقد مُهر زمانی‌اند؛ اندیس‌ها «دقیقهٔ نسبی» هستند.\n"
            "۴. برچسب نقطه‌ای فقط برای نیمهٔ آزمون وجود دارد؛ دادهٔ آموزش "
            "«تأییدشدهٔ عادی» نیست و صرفاً مرجعِ عمدتاً-عادی رفتار سرور است.\n"
            "۵. برچسب «ناهنجاری» به معنای خرابی آیندهٔ سرویس نیست."
        )

        if data["interp"] is not None:
            rtl(
                "### فایل تفسیر ناهنجاری‌ها (interpretation_label)\n"
                "برای ۱۱ رویداد از ۱۲ رویداد، سازندگان مجموعه‌داده گفته‌اند کدام "
                "شاخص‌ها عامل بوده‌اند:"
            )
            st.dataframe(
                data["interp"][["start", "end_exclusive", "length", "n_dims", "dim_names"]],
                use_container_width=True,
            )

    rtl(
        "**منابع:** Su et al., KDD 2019 (OmniAnomaly / SMD) · Liu et al., ICDM 2008 "
        "(Isolation Forest) · مخزن رسمی: `github.com/NetManAIOps/OmniAnomaly`",
        muted=True,
    )

# ================================================================== footer
st.markdown(
    "<div class='footer'>داشبورد آموزشی — همهٔ نتایج از اجرای واقعی پروژه · "
    "حالت آفلاین: فایل‌های محلی data/processed و results</div>",
    unsafe_allow_html=True,
)
