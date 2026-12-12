"""Building each model's input columns from the raw values (u, g, r, i, z, redshift, alpha, delta).

The notebook trains the models on different representations of the same measurements:
colour indices, a symmetric-log redshift, and sine/cosine of the right ascension.
Each model's summary JSON lists the exact columns it expects, so the app builds those and nothing else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALL_INPUT_COLS, COLOR_PAIRS, REDSHIFT_LINEAR_THRESHOLD

# Which raw columns each derived column is computed from
_DEPENDS_ON = {
    **{f"{a}_{b}": (a, b) for a, b in COLOR_PAIRS},
    "redshift_symlog": ("redshift",),
    "alpha_sin": ("alpha",),
    "alpha_cos": ("alpha",),
}


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Return df plus every derived column that can be computed from the raw columns it holds."""
    out = df.copy()
    for a, b in COLOR_PAIRS:
        if a in out and b in out:
            out[f"{a}_{b}"] = out[a] - out[b]
    if "redshift" in out:
        z = out["redshift"]
        # Symmetric log (notebook Section 6.9): linear near 0, logarithmic for large redshift
        out["redshift_symlog"] = np.sign(z) * np.log10(1 + np.abs(z) / REDSHIFT_LINEAR_THRESHOLD)
    if "alpha" in out:
        radians = np.deg2rad(out["alpha"])
        out["alpha_sin"] = np.sin(radians)
        out["alpha_cos"] = np.cos(radians)
    return out


def inputs_for(features: list[str]) -> list[str]:
    """The raw columns a user must supply for a model that uses `features`, in canonical order."""
    needed: set[str] = set()
    for name in features:
        needed.update(_DEPENDS_ON.get(name, (name,)))
    return [col for col in ALL_INPUT_COLS if col in needed]
