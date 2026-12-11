"""Example objects for the three example buttons, and the session state that holds the inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from .config import ALL_INPUT_COLS, INPUT_COLS, MEDIAN_SKY, ROOT

# Five real GALAXY rows printed by df.head() in Section 4.1 of the notebook (including their sky position)
REAL_GALAXIES = [
    dict(u=23.87882, g=22.27530, r=20.39501, i=19.16573, z=18.79371, redshift=0.634794, alpha=135.689107, delta=32.494632),
    dict(u=24.77759, g=22.83188, r=22.58444, i=21.16812, z=21.61427, redshift=0.779136, alpha=144.826101, delta=31.274185),
    dict(u=25.26307, g=22.66389, r=20.60976, i=19.34857, z=18.94827, redshift=0.644195, alpha=142.188790, delta=35.582444),
    dict(u=22.13682, g=23.77656, r=21.61162, i=20.50454, z=19.25010, redshift=0.932346, alpha=338.741038, delta=-0.402828),
    dict(u=19.43718, g=17.58028, r=16.49747, i=15.97711, z=15.54461, redshift=0.116123, alpha=345.282593, delta=21.183866),
]

# Typical-looking values (illustrative, not specific catalogue objects); the sky position is the dataset median
ILLUSTRATIVE = {
    "STAR": dict(u=20.90, g=19.60, r=18.90, i=18.60, z=18.40, redshift=-0.00006, **MEDIAN_SKY),
    "QSO": dict(u=20.40, g=20.10, r=19.90, i=19.70, z=19.60, redshift=1.62, **MEDIAN_SKY),
}


@st.cache_data(show_spinner=False)
def load_test_examples(model_dir: str) -> pd.DataFrame | None:
    """Real held-out objects from the notebook's test split (test_features.csv), if the file can be found."""
    roots = [Path(model_dir).parent, ROOT, Path.cwd()]
    subfolders = ("data/processed", "data", "artifacts/data/processed", "artifacts/data")

    path = next(
        (r / sub / "test_features.csv" for r in roots for sub in subfolders if (r / sub / "test_features.csv").is_file()),
        None,
    )
    if path is None:
        for root in roots:
            hits = list((root / "data").rglob("test_features.csv")) if (root / "data").is_dir() else []
            if hits:
                path = hits[0]
                break
    if path is None:
        return None
    try:
        header = pd.read_csv(path, nrows=0).columns
        wanted = [c for c in ALL_INPUT_COLS + ["class"] if c in header]
        if not set(INPUT_COLS + ["class"]).issubset(wanted):
            return None
        return pd.read_csv(path, usecols=wanted).dropna()
    except Exception:
        return None


def init_state() -> None:
    """Start with a real galaxy loaded in the inputs.

    The sky-position boxes only exist on some model tabs; assigning every key on each run keeps their
    values alive while they are hidden.
    """
    first = {k: float(v) for k, v in REAL_GALAXIES[0].items()}
    for key, value in first.items():
        st.session_state[key] = st.session_state.get(key, value)
    st.session_state.setdefault("true_label", "GALAXY")
    st.session_state.setdefault("example_vals", dict(first))


def current_row() -> dict[str, float]:
    """All eight values currently held in the inputs."""
    return {k: float(st.session_state[k]) for k in ALL_INPUT_COLS}


def apply_example(kind: str, test_examples: pd.DataFrame | None) -> None:
    """Button callback: put an example object of class `kind` into the inputs."""
    if test_examples is not None and (test_examples["class"] == kind).any():
        picked = test_examples[test_examples["class"] == kind].sample(1).iloc[0]
        values = {k: float(picked[k]) for k in ALL_INPUT_COLS if k in picked.index}
        for key, default in MEDIAN_SKY.items():  # in case the test file has no sky position
            values.setdefault(key, default)
        label = kind
    elif kind == "GALAXY":
        values, label = dict(REAL_GALAXIES[np.random.randint(len(REAL_GALAXIES))]), "GALAXY"
    else:
        values, label = dict(ILLUSTRATIVE[kind]), None  # illustrative: no catalogue label

    for key, value in values.items():
        st.session_state[key] = float(value)
    st.session_state["true_label"] = label
    st.session_state["example_vals"] = {k: float(v) for k, v in values.items()}


def sample_csv_frame() -> pd.DataFrame:
    """Rows for the "Download a sample CSV" button (includes alpha and delta for the models that use them)."""
    return pd.DataFrame([*REAL_GALAXIES, ILLUSTRATIVE["STAR"], ILLUSTRATIVE["QSO"]])[ALL_INPUT_COLS]
