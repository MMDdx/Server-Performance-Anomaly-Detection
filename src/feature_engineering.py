"""
feature_engineering.py
======================
Time-series feature construction for the SMD machine-1-3 data.

Policy (documented in docs/METHODOLOGY.md):
- Only TRAILING (backward-looking) windows are used, so no future information
  can leak into a feature value.
- Rolling statistics use ``min_periods=1`` so the first points of a series are
  computed from the available history instead of becoming NaN.
- The first-difference of the first observation is defined as 0.
- Constant (zero-variance) columns detected on the TRAINING set are excluded
  from every model feature set; they carry no signal and would make z-scores
  undefined (0/0).
"""

from __future__ import annotations

import pandas as pd

ROLLING_WINDOW = 10  # minutes (SMD sampling interval = 1 minute)


def find_constant_columns(train_df: pd.DataFrame) -> list[str]:
    """Return columns with zero variance on the training set."""
    return [c for c in train_df.columns if train_df[c].nunique() <= 1]


def build_engineered_features(
    df: pd.DataFrame,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    """Build temporal features for every column of ``df``.

    For each input column ``m`` three features are produced:
      - ``m_roll_mean`` : trailing rolling mean over ``window`` minutes
      - ``m_roll_std``  : trailing rolling standard deviation over ``window`` minutes
      - ``m_diff``      : difference from the previous minute (first value = 0)

    The returned frame has ``3 * n_columns`` columns, in a deterministic order.
    """
    parts: list[pd.DataFrame] = []
    for col in df.columns:
        series = df[col]
        roll = series.rolling(window=window, min_periods=1)
        parts.append(
            pd.DataFrame(
                {
                    f"{col}_roll_mean": roll.mean(),
                    f"{col}_roll_std": roll.std(),
                    f"{col}_diff": series.diff(),
                },
                index=df.index,
            )
        )
    engineered = pd.concat(parts, axis=1)
    # rolling std of a single observation is NaN by definition -> the very
    # first row of each series; diff of the first observation is NaN as well.
    engineered = engineered.fillna(0.0)
    return engineered


def feature_description(metrics: list[str]) -> pd.DataFrame:
    """Human-readable description of the raw + engineered feature families."""
    rows = [
        {"feature": m, "family": "raw",
         "description": f"مقدار خام استانداردشدهٔ متریک {m} در همان دقیقه"}
        for m in metrics
    ]
    rows += [
        {"feature": f"{m}_{suffix}", "family": family, "description": desc}
        for m in metrics
        for suffix, family, desc in [
            ("roll_mean", "rolling", f"میانگین متحرک پس‌نگر (پنجرهٔ {ROLLING_WINDOW} دقیقه)"),
            ("roll_std", "rolling", f"انحراف معیار متحرک پس‌نگر (پنجرهٔ {ROLLING_WINDOW} دقیقه)"),
            ("diff", "difference", "تفاضل نسبت به دقیقهٔ قبل"),
        ]
    ]
    return pd.DataFrame(rows)
