"""Classifying a whole uploaded table."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import Classifier
from .validation import physical_mask


class MissingColumnsError(ValueError):
    def __init__(self, missing: list[str], found: list[str]):
        super().__init__(f"Missing required column(s): {', '.join(missing)}")
        self.missing, self.found = missing, found


@dataclass
class BatchResult:
    table: pd.DataFrame            # what the user sees and downloads: the inputs, then the predictions
    valid: pd.Series               # True for rows that were classified
    true_class: pd.Series | None   # the file's own `class` column, kept only to score the predictions (never shown)

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def n_skipped(self) -> int:
        return int((~self.valid).sum())


def classify_frame(clf: Classifier, raw: pd.DataFrame) -> BatchResult:
    """Classify every usable row of `raw`. Column names are matched ignoring case; extra columns are ignored."""
    required = clf.inputs  # u, g, r, i, z, redshift, plus alpha and delta for models that use the sky position
    lookup = {str(c).strip().lower(): c for c in raw.columns}
    missing = [c for c in required if c not in lookup]
    if missing:
        raise MissingColumnsError(missing, [str(c) for c in raw.columns])

    data = pd.DataFrame({c: pd.to_numeric(raw[lookup[c]], errors="coerce") for c in required})
    valid = np.isfinite(data).all(axis=1) & physical_mask(data)  # skipped rows get blank predictions

    # Result columns, in this order: confidence, one probability per class, then the predicted class last
    predictions = pd.DataFrame(index=data.index)
    if valid.any():
        proba = clf.predict_proba(data[valid])
        predictions = proba.add_prefix("p_")
        predictions.insert(0, "confidence", proba.max(axis=1))
        predictions["predicted_class"] = proba.idxmax(axis=1)

    true_class = raw[lookup["class"]].astype(str).str.upper() if "class" in lookup else None
    return BatchResult(table=pd.concat([data, predictions], axis=1), valid=valid, true_class=true_class)
