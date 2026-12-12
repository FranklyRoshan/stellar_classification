"""Thin wrappers that give every model the same predict_proba(X) -> array in class-index order."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SklearnBackend:
    """Random Forest, Logistic Regression and KNN (scikit-learn estimators or pipelines)."""

    def __init__(self, estimator, class_weights: np.ndarray | None = None):
        self.estimator = estimator
        self.class_weights = class_weights  # only set for a KNN saved with the "prior-corrected vote" rule

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        try:  # forests predict faster in parallel on big files; single rows do not need threads
            self.estimator.set_params(n_jobs=1 if len(X) < 2000 else -1)
        except Exception:
            pass
        proba = self.estimator.predict_proba(X)
        proba = proba[:, np.argsort(self.estimator.classes_)]  # class-index order
        if self.class_weights is not None:  # notebook Section 11: multiply by balanced class weights, renormalise
            proba = proba * self.class_weights
            proba = proba / proba.sum(axis=1, keepdims=True)
        return proba


class XGBoostBackend:
    def __init__(self, classifier):
        self.classifier = classifier

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.classifier.predict_proba(X))
