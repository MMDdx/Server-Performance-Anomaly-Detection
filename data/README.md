# ساختار پوشهٔ data

## data/raw/ — دادهٔ خام (در ZIP پروژه نیست)

فایل‌های خام مجموعه‌دادهٔ SMD این‌جا قرار می‌گیرند. **عمداً در بستهٔ تحویلی پروژه قرار داده نشده‌اند** و باید با اسکریپت زیر دانلود شوند (فقط ۳ فایلِ موجودیت `machine-1-3` + فایل اختیاری تفسیر — حدود ۱۵ مگابایت؛ کل مجموعه‌داده دانلود نمی‌شود):

```powershell
python download_data.py
```

ساختار پس از دانلود:

```text
data/raw/
├── train/machine-1-3.txt                 (23,702 سطر × 38 ستون، بدون هدر)
├── test/machine-1-3.txt                  (23,703 سطر × 38 ستون، بدون هدر)
├── test_label/machine-1-3.txt            (23,703 سطر، برچسب دودویی)
└── interpretation_label/machine-1-3.txt  (۱۱ رویداد ناهنجاری + ابعاد عامل)
```

**منبع:** [NetManAIOps/OmniAnomaly — ServerMachineDataset](https://github.com/NetManAIOps/OmniAnomaly)
**ارجاع علمی:** Su et al., "Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network", KDD 2019.

**نکتهٔ مجوز:** این مجموعه‌داده برای استفادهٔ آموزشی/پژوهشی منتشر شده است؛ دادهٔ خام بازتوزیع نمی‌شود و در گیت‌همچین پروژه هم ignore شده است (`.gitignore`).

## data/processed/ — کش پردازش‌شده (در ZIP پروژه هست؛ پایهٔ اجرای آفلاین)

| فایل | تولیدکننده | محتوا |
|---|---|---|
| `machine-1-3_train.parquet` | دفترچهٔ ۰۱ | ۳۸ متریکِ آموزش (float32) — همان مقادیر خام، بدون تبدیل |
| `machine-1-3_test.parquet` | دفترچهٔ ۰۱ | ۳۸ متریک آزمون + ستون `label` |
| `machine-1-3_interpretation.parquet` | دفترچهٔ ۰۱ | جدول ۱۱ رویداد تفسیرشده (شروع/پایان/ابعاد عامل) |
| `machine-1-3_test_predictions.parquet` | دفترچهٔ ۰۴ | نمره و پیش‌بینی هر سه مدل روی آزمون + برچسب واقعی |
| `feature_description.csv` | دفترچهٔ ۰۳ | توصیف ۱۳۶ ویژگی مدل کامل (خام + زمانی) |

این کش‌ها **خروجی واقعی اجرای دفترچه‌ها** هستند (تاریخ تولید: ۲۰۲۶-۱۲-۲۸، seed=۴۲) و به داشبورد و دفترچه‌های ۰۲ تا ۰۵ اجازه می‌دهند کاملاً آفلاین اجرا شوند. برای بازتولید از صفر: `python download_data.py` سپس اجرای دفترچه‌ها به ترتیب ۰۱ تا ۰۵.
