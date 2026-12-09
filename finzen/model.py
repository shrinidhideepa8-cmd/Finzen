"""Transaction model with an honest "I'm not sure".

- A random forest learns the fraud patterns in the labels the bank had at
  training time (late and imperfect, see generator.known_labels).
- The newest payments are kept out of training: most of their fraud has not
  been reported yet, so they would teach the model that fresh fraud is
  genuine. How many weeks to hold back (the "label maturity window") is
  chosen on validation weeks.
- Those held-back weeks are not wasted: the model has never seen them, so
  they calibrate split-conformal confidence bands, one per class:
      fraud-like   the score is as high as at least 90% of reported fraud
      genuine      the score is as low as at least 90% of genuine payments
      unsure       both or neither
- The guarantee only holds while new payments resemble old ones. The drift
  alarm (finguard.drift) is what tells you when that stops being true.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .features import FEATURES

ALPHA = 0.10


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile."""
    n = len(scores)
    if n == 0:
        return 1.0
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(np.sort(scores)[k - 1])


@dataclass
class FraudModel:
    forest: RandomForestClassifier
    fraud_line: float = 0.5      # risk at or above this is "fraud-like"
    genuine_line: float = 0.0    # risk at or below this is "genuine"
    threshold: float = 0.5       # hold line, chosen by money
    trained_until: str = ""
    labels_used: int = 0
    held_back_weeks: int = 0
    features: tuple = field(default=tuple(FEATURES))

    def risk(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest.predict_proba(X[list(self.features)])[:, 1]

    def band(self, risk) -> np.ndarray:
        risk = np.asarray(risk)
        f = risk >= self.fraud_line
        g = risk <= self.genuine_line
        return np.where(f & ~g, "fraud", np.where(g & ~f, "genuine", "unsure"))


def _forest(X, y, seed, n_estimators):
    return RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=3, max_features="sqrt",
        class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
    ).fit(X[FEATURES], y)


def fit(X: pd.DataFrame, y: pd.Series, seed: int = 7, calibrate_from=None, alpha: float = ALPHA,
        n_estimators: int = 250) -> FraudModel:
    """Train on every row except `calibrate_from` (the held-back recent rows),
    then calibrate the bands on those held-back rows."""
    cal = np.zeros(len(y), bool) if calibrate_from is None else np.asarray(calibrate_from)
    forest = _forest(X[~cal], y[~cal], seed, n_estimators)
    m = FraudModel(forest, labels_used=int(np.sum(np.asarray(y)[~cal])))
    yy = np.asarray(y)[cal]
    if cal.any() and (yy == 1).any():
        pp = forest.predict_proba(X[cal][FEATURES])[:, 1]
        m.fraud_line = round(1 - conformal_quantile(1 - pp[yy == 1], alpha), 4)
        m.genuine_line = round(conformal_quantile(pp[yy == 0], alpha), 4)
    return m


def importances(model: FraudModel) -> dict:
    return dict(sorted(zip(model.features, model.forest.feature_importances_.round(4)), key=lambda kv: -kv[1]))
