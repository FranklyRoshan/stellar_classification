"""Checks on input values."""

from __future__ import annotations

import pandas as pd
from markupsafe import Markup

from .config import COLOR_COLS, COLOR_PAIRS, RAW_BANDS, MAG_MAX, MAG_MIN, TRAIN_RANGE
from .models import Classifier


def range_warnings(row: dict[str, float], clf: Classifier) -> list[Markup]:
    """One warning per value the model uses that lies outside the range seen in training."""
    full = {**row, **{f"{a}_{b}": row[a] - row[b] for a, b in COLOR_PAIRS}}
    checked = list(clf.inputs) + [c for c in COLOR_COLS if c in clf.features]
    warnings = []
    for name in checked:
        low, high = TRAIN_RANGE[name]
        value = full[name]
        if value < low or value > high:
            warnings.append(
                Markup("<code>{}</code> = {:.4g} is outside the range seen in training ({:g} to {:g}). "
                       "The model may be less reliable here.").format(name, value, low, high)
            )
    return warnings


def physical_mask(data: pd.DataFrame) -> pd.Series:
    """True for rows whose brightness values are physically plausible (drops -9999 and similar)."""
    bands = [b for b in RAW_BANDS if b in data.columns]
    return data[bands].apply(lambda col: col.between(MAG_MIN, MAG_MAX)).all(axis=1)
