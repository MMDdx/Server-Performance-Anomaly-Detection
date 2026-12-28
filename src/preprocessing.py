"""
preprocessing.py
================
Reproducible preprocessing pipeline for the SMD machine-1-3 project.

Core policy (docs/METHODOLOGY.md):
- Every transformation (scaling) is FIT ON THE TRAINING SET ONLY and then
  applied unchanged to the test set.
- Chronological order is never shuffled.
- Constant columns are identified on the training set and excluded from all
  model feature sets.
- The pipeline object is persisted (joblib) so the exact transformation used
  in the experiments can be re-applied later (e.g. in the dashboard).
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data_loader import MODELS_DIR, METRIC_NAMES
from .feature_engineering import (
    ROLLING_WINDOW,
    build_engineered_features,
    find_constant_columns,
)

PIPELINE_PATH = MODELS_DIR / "preprocessing_pipeline.joblib"


def quality_report(df: pd.DataFrame, name: str) -> dict:
    """Basic data-quality statistics for a raw split."""
    numeric = df.select_dtypes(include=[np.number])
    return {
        "split": name,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_missing_values": int(df.isna().to_numpy().sum()),
        "n_infinite_values": int(np.isinf(numeric.to_numpy()).sum()),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "n_constant_columns": len(find_constant_columns(df)),
        "constant_columns": find_constant_columns(df),
        "value_range": [float(numeric.to_numpy().min()), float(numeric.to_numpy().max())],
    }


class PreprocessingPipeline:
    """Fit-on-train preprocessing for both model variants.

    Attributes after ``fit``:
      - constant_columns_ : columns dropped (zero variance on train)
      - feature_columns_  : informative raw metrics kept for modelling
      - raw_scaler_       : StandardScaler fitted on train raw metrics
      - eng_scaler_       : StandardScaler fitted on train engineered features
    """

    def __init__(self, window: int = ROLLING_WINDOW):
        self.window = window
        self.constant_columns_: list[str] = []
        self.feature_columns_: list[str] = []
        self.raw_scaler_: StandardScaler | None = None
        self.eng_scaler_: StandardScaler | None = None

    # ------------------------------------------------------------------
    def fit(self, train_raw: pd.DataFrame) -> "PreprocessingPipeline":
        """Fit all transformations on the TRAINING split only."""
        self.constant_columns_ = find_constant_columns(train_raw)
        self.feature_columns_ = [
            c for c in train_raw.columns if c not in self.constant_columns_
        ]

        train_kept = train_raw[self.feature_columns_]
        self.raw_scaler_ = StandardScaler().fit(train_kept.to_numpy())

        engineered = build_engineered_features(train_kept, window=self.window)
        self.eng_scaler_ = StandardScaler().fit(engineered.to_numpy())
        return self

    # ------------------------------------------------------------------
    def transform_raw(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Standardised informative raw metrics (34 columns for machine-1-3)."""
        kept = raw_df[self.feature_columns_]
        scaled = self.raw_scaler_.transform(kept.to_numpy())
        return pd.DataFrame(scaled, index=raw_df.index, columns=self.feature_columns_)

    def transform_full(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Standardised raw + engineered features (3 * n_informative columns).

        Engineered features are computed on the raw (pre-scaling) values with
        trailing windows and then standardised with the train-fitted scaler.
        """
        kept = raw_df[self.feature_columns_]
        raw_scaled = pd.DataFrame(
            self.raw_scaler_.transform(kept.to_numpy()),
            index=raw_df.index,
            columns=self.feature_columns_,
        )
        engineered = build_engineered_features(kept, window=self.window)
        eng_scaled = pd.DataFrame(
            self.eng_scaler_.transform(engineered.to_numpy()),
            index=raw_df.index,
            columns=engineered.columns,
        )
        return pd.concat([raw_scaled, eng_scaled], axis=1)

    # ------------------------------------------------------------------
    def z_scores(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Per-feature z-scores of the informative raw metrics.

        This is the basis of the statistical baseline; identical to
        ``transform_raw`` but expressed as a named concept for teaching.
        """
        return self.transform_raw(raw_df)

    # ------------------------------------------------------------------
    def save(self, path=None) -> None:
        path = path or PIPELINE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=None) -> "PreprocessingPipeline":
        path = path or PIPELINE_PATH
        return joblib.load(path)


def expected_feature_counts(n_metrics: int = len(METRIC_NAMES)) -> dict:
    """Document how many features each model variant uses (before seeing data)."""
    n_informative = n_metrics - 4  # machine-1-3: 4 constant columns (verified)
    return {
        "n_raw_metrics": n_metrics,
        "n_informative": n_informative,
        "n_features_if_raw": n_informative,
        "n_features_if_full": 4 * n_informative,
    }
