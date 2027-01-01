#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""بررسی بارگذاری داشبورد Streamlit (سبک و بدون مرورگر)
==========================================================

این اسکریپت با API رسمی تست Streamlit (`streamlit.testing.v1.AppTest`)
داشبورد `app.py` را **در همان فرایند** اجرا و بررسی می‌کند که:

  ۱) بدون هیچ خطایی بالا بیاید؛
  ۲) دقیقاً چهار بخش با نام‌های درست داشته باشد
     (معرفی پروژه / مشاهدهٔ رفتار سرور / نتایج مدل‌های هوشمند / دربارهٔ پروژه)؛
  ۳) اعداد کلیدی نمایش‌داده‌شده (۳۸ شاخص، ۴۷٬۴۰۵ نقطه، ۸۱۷ ناهنجاری،
     F1های ۰٫۱۷۵ / ۰٫۲۳۱ / ۰٫۴۱۵) واقعاً روی صفحه رندر شده باشند؛
  ۴) بخش‌های فنی (Random Seed، Threshold، معیارهای پیشرفته) فقط داخل
     expander باشند، نه در صفحهٔ اصلی.

با گزینهٔ `--offline` اتصال‌های شبکهٔ خارجی در سطح socket مسدود می‌شوند و
داشبورد باید همچنان بدون خطا بالا بیاید — این همان اثباتِ «کارکرد آفلاین»
است (داشبورد فقط از فایل‌های محلی می‌خواند).

اجرا (از ریشهٔ پروژه):
    python scripts/check_dashboard.py
    python scripts/check_dashboard.py --offline

خروج: کد ۰ = همه‌چیز درست؛ کد ۱ = مشکل پیدا شد.
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_TABS = [
    "معرفی پروژه",
    "مشاهدهٔ رفتار سرور",
    "نتایج مدل‌های هوشمند",
    "دربارهٔ پروژه",
]

MUST_RENDER = [
    "۴۷٬۴۰۵",   # کل نقاط داده
    "۸۱۷",      # برچسب‌های واقعی ناهنجاری آزمون
    "۱۲",       # بازه‌های پیوسته
    "۳۸",       # شاخص‌ها
    "۰٫۴۱۵",    # F1 بهترین مدل (if_full)
    "۰٫۲۳۱",    # F1 مدل IF خام
    "۰٫۱۷۵",    # F1 خط پایه Z-Score
    "Server Machine Dataset",
    "تشخیص درست",
    "هشدار اشتباه",
]

failures: list[str] = []
checks = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global checks
    checks += 1
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(label)


def enable_offline_mode() -> None:
    """مسدودسازی هر اتصال شبکهٔ غیرمحلی در سطح socket (شبیه اینترنت قطع)."""

    local_hosts = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}

    orig_connect = socket.socket.connect
    orig_create = socket.create_connection
    orig_getaddr = socket.getaddrinfo

    class OfflineBlocked(Exception):
        pass

    def guarded_connect(self, address):  # noqa: ANN001
        host = address[0] if isinstance(address, tuple) else str(address)
        if isinstance(host, str) and (host in local_hosts or host.startswith("/")):
            return orig_connect(self, address)
        raise OfflineBlocked(f"offline mode: connect to {host!r} blocked")

    def guarded_create(address, *a, **kw):  # noqa: ANN001
        host = address[0] if isinstance(address, tuple) else str(address)
        if isinstance(host, str) and host in local_hosts:
            return orig_create(address, *a, **kw)
        raise OfflineBlocked(f"offline mode: create_connection to {host!r} blocked")

    def guarded_getaddr(host, *a, **kw):  # noqa: ANN001
        if isinstance(host, str) and (host in local_hosts or host.startswith("/")):
            return orig_getaddr(host, *a, **kw)
        raise OfflineBlocked(f"offline mode: DNS lookup for {host!r} blocked")

    socket.socket.connect = guarded_connect
    socket.create_connection = guarded_create
    socket.getaddrinfo = guarded_getaddr
    print("حالت آفلاین فعال شد: هر اتصال غیرمحلی در سطح socket مسدود است.\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true",
        help="مسدودسازی شبکهٔ خارجی — داشبورد باید فقط با فایل‌های محلی بالا بیاید",
    )
    args = parser.parse_args()

    if args.offline:
        enable_offline_mode()

    from streamlit.testing.v1 import AppTest

    print("=" * 72)
    print("بررسی بارگذاری داشبورد — app.py"
          + (" (حالت آفلاین: شبکه مسدود)" if args.offline else ""))
    print("=" * 72)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()

    # ۱) بدون خطا
    check("داشبورد بدون استثنا اجرا شد", len(at.exception) == 0,
          "" if not at.exception else str(at.exception[0].value)[:300])

    # ۲) چهار بخش با نام درست
    tab_names = []
    for t in at.tabs:
        name = getattr(t, "label", None) or getattr(t, "name", "") or ""
        tab_names.append(str(name))
    for expected in EXPECTED_TABS:
        check(f"بخش «{expected}» وجود دارد",
              any(expected in n for n in tab_names))
    check("دقیقاً ۴ بخش وجود دارد (نه بیشتر)", len(tab_names) == 4,
          f"{len(tab_names)} بخش: {tab_names}")

    # ۳) اعداد کلیدی روی صفحه رندر شده‌اند
    all_md = " ".join(m.value for m in at.markdown)
    all_md += " ".join(str(c.value) if hasattr(c, "value") else "" for c in at.caption)
    for token in MUST_RENDER:
        check(f"عدد/عبارت «{token}» روی صفحه رندر شده", token in all_md)

    # ۴) تنظیمات فنی فقط داخل expander (تفکیک دقیق عناصر داخل/خارج expander)
    exp_md_ids, exp_df_ids = set(), set()
    for e in at.expander:
        for m in getattr(e, "markdown", []):
            exp_md_ids.add(id(m))
        for d in getattr(e, "dataframe", []):
            exp_df_ids.add(id(d))

    outside_md = " ".join(
        m.value for m in at.markdown if id(m) not in exp_md_ids
    )
    outside_dfs = " ".join(
        str(d.value) for d in at.dataframe if id(d) not in exp_df_ids
    )
    outside_all = outside_md + " " + outside_dfs
    for token in ("Random Seed", "SHA-256", "Point-Adjusted F1", "PR-AUC"):
        check(f"«{token}» فقط داخل بخش بازشونده است",
              token not in outside_all)

    # ۵) عنوان تب‌ها/بخش‌ها همان چهار نام ساده است (نه نام‌های فنی قدیمی)
    for old_name in ("نمای کلی", "ارزیابی مدل‌ها", "ناهنجاری‌ها", "تحلیل پیشرفته"):
        check(f"نام فنی قدیمی «{old_name}» حذف شده", old_name not in " ".join(tab_names))

    print("=" * 72)
    if failures:
        print(f"نتیجه: {len(failures)} مورد از {checks} بررسی شکست خورد:")
        for f in failures:
            print(f"  ✗ {f}")
        return 1
    print(f"نتیجه: هر {checks} بررسی با موفقیت انجام شد — داشبورد سالم است"
          + (" و کاملاً آفلاین کار می‌کند." if args.offline else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
