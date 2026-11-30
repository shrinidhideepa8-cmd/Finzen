"""Transaction model: a supervised forest plus an unsupervised anomaly detector.

- RandomForest learns the fraud patterns seen in training.
- IsolationForest is trained on normal transactions only, so it can notice
  "unusual" even for tactics it has never seen.
- risk = (1 - w) * forest probability + w * anomaly score, with w chosen on the
  validation weeks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from .features import FEATURES


@dataclass
class FraudModel:
    forest: RandomForestClassifier
    iso: IsolationForest
    iso_lo: float
    iso_hi: float
    anomaly_weight: float = 0.0
    threshold: float = 0.5
    features: tuple = tuple(FEATURES)

    def anomaly(self, X: pd.DataFrame) -> np.ndarray:
        raw = -self.iso.score_samples(X[list(self.features)])  # higher = more unusual
        return np.clip((raw - self.iso_lo) / (self.iso_hi - self.iso_lo + 1e-9), 0, 1)

    def forest_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest.predict_proba(X[list(self.features)])[:, 1]

    def risk(self, X: pd.DataFrame) -> np.ndarray:
        w = self.anomaly_weight
        return (1 - w) * self.forest_proba(X) + w * self.anomaly(X)


def fit(X: pd.DataFrame, y: pd.Series, seed: int = 7) -> FraudModel:
    forest = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, max_features="sqrt",
        class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
    ).fit(X[FEATURES], y)
    normal = X[y == 0][FEATURES]
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=seed, n_jobs=-1).fit(normal)
    raw = -iso.score_samples(normal)
    return FraudModel(forest, iso, float(np.quantile(raw, 0.5)), float(np.quantile(raw, 0.999)))


def importances(model: FraudModel) -> dict:
    return dict(sorted(zip(model.features, model.forest.feature_importances_.round(4)), key=lambda kv: -kv[1]))
