"""
anomaly_detection.py
====================
The two anomaly-detection approaches compared in this project.

1) ZScoreBaseline - a traditional statistical baseline.
   Per-feature z-scores are computed with the TRAINING mean/std; a point is
   flagged anomalous if ANY informative metric deviates more than ``threshold``
   standard deviations from its training mean (classic k-sigma rule, k = 3,
   fixed BEFORE looking at test labels). The anomaly score of a point is the
   maximum absolute z-score over all metrics, which allows threshold-free
   metrics such as PR-AUC / ROC-AUC.

2) IsolationForestAnomalyDetector - the main machine-learning model.
   The Isolation Forest (Liu et al., 2008) is fitted on the (unlabelled)
   training split. The anomaly score is ``-score_samples`` (larger = more
   anomalous). The decision threshold is the (1 - contamination) quantile of
   the TRAINING anomaly scores, i.e. the policy "flag the most anomalous
   contamination-fraction of training points as the reference threshold".
   The threshold is therefore defined WITHOUT ever touching test labels.

Both detectors implement the scikit-learn-style API:
    fit(X) -> self, anomaly_score(X) -> np.ndarray, predict(X) -> np.ndarray
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .data_loader import MODELS_DIR

RANDOM_STATE = 42          # fixed seed everywhere in the project
DEFAULT_Z_THRESHOLD = 3.0  # classic 3-sigma policy, pre-registered
DEFAULT_CONTAMINATION = 0.01  # 1% of training points, pre-registered policy


# ==========================================================================
# 1) Statistical baseline
# ==========================================================================
class ZScoreBaseline:
    """Maximum-|z| anomaly detector with a k-sigma decision rule."""

    name = "zscore_baseline"
    display_name = "خط پایه آماری (Z-Score)"

    def __init__(self, threshold: float = DEFAULT_Z_THRESHOLD):
        self.threshold = threshold
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.columns_: list[str] | None = None

    def fit(self, X: pd.DataFrame) -> "ZScoreBaseline":
        """Learn per-feature mean/std from the TRAINING split only."""
        self.columns_ = list(X.columns)
        values = X.to_numpy(dtype=np.float64)
        self.mean_ = values.mean(axis=0)
        std = values.std(axis=0)
        std = np.where(std == 0.0, 1.0, std)  # guard: constant features
        self.std_ = std
        return self

    def z_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        z = (X.to_numpy(dtype=np.float64) - self.mean_) / self.std_
        return pd.DataFrame(z, index=X.index, columns=X.columns)

    def anomaly_score(self, X: pd.DataFrame) -> np.ndarray:
        """Maximum absolute z-score over all metrics (higher = more anomalous)."""
        z = np.abs(self.z_scores(X).to_numpy())
        return z.max(axis=1)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """1 if any metric deviates more than ``threshold`` sigmas, else 0."""
        return (self.anomaly_score(X) > self.threshold).astype(np.int64)

    # ------------------------------------------------------------------
    def save(self, path=None) -> None:
        path = path or (MODELS_DIR / f"{self.name}.joblib")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=None) -> "ZScoreBaseline":
        return joblib.load(path or (MODELS_DIR / "zscore_baseline.joblib"))


# ==========================================================================
# 2) Isolation Forest
# ==========================================================================
class IsolationForestAnomalyDetector:
    """Isolation Forest with a train-quantile decision threshold."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: int = 256,
        contamination: float = DEFAULT_CONTAMINATION,
        random_state: int = RANDOM_STATE,
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.model_: IsolationForest | None = None
        self.threshold_: float | None = None
        self.train_score_quantile_ref_: float | None = None

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame) -> "IsolationForestAnomalyDetector":
        """Fit on the unlabelled training split and fix the threshold.

        The threshold is the (1 - contamination) quantile of the training
        anomaly scores - i.e. the score above which exactly ``contamination``
        of training points would be flagged. Test labels are never used.
        """
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination="auto",  # unused for predictions; we set our own threshold
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model_.fit(X.to_numpy(dtype=np.float64))
        train_scores = self.anomaly_score(X)
        self.threshold_ = float(np.quantile(train_scores, 1.0 - self.contamination))
        self.train_score_quantile_ref_ = float(
            np.mean(train_scores > self.threshold_)
        )
        return self

    # ------------------------------------------------------------------
    def anomaly_score(self, X: pd.DataFrame) -> np.ndarray:
        """-score_samples: larger values = more anomalous points."""
        scores = -self.model_.score_samples(X.to_numpy(dtype=np.float64))
        return scores

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.anomaly_score(X) > self.threshold_).astype(np.int64)

    # ------------------------------------------------------------------
    def save(self, path=None) -> None:
        path = path or (MODELS_DIR / f"{self.name}.joblib")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model_,
                "threshold": self.threshold_,
                "params": {
                    "n_estimators": self.n_estimators,
                    "max_samples": self.max_samples,
                    "contamination": self.contamination,
                    "random_state": self.random_state,
                },
            },
            path,
        )

    @staticmethod
    def load(path=None) -> dict:
        return joblib.load(path)


def make_if_raw() -> IsolationForestAnomalyDetector:
    """IF variant trained on the standardised raw metrics."""
    detector = IsolationForestAnomalyDetector()
    detector.name = "if_raw"
    detector.display_name = "Isolation Forest (ویژگی‌های خام)"
    return detector


def make_if_full() -> IsolationForestAnomalyDetector:
    """IF variant trained on raw + engineered temporal features."""
    detector = IsolationForestAnomalyDetector()
    detector.name = "if_full"
    detector.display_name = "Isolation Forest (خام + ویژگی‌های زمانی)"
    return detector
