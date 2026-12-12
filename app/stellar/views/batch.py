"""Batch results, shown under the cards once a CSV is uploaded."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import results_table
from ..config import ALL_INPUT_COLS, CLASS_META
from ..models import Classifier
from ..pipeline import MissingColumnsError, classify_frame
from ..rendering import html, note, section_head
from .layout import cards_row

LARGE_FILE_ROWS = 10_000  # above this, the file is probably the full dataset the model trained on


def render(clf: Classifier, uploaded) -> None:
    try:
        raw = pd.read_csv(uploaded)
    except Exception as exc:
        section_head("Batch results")
        st.error(f"That file could not be read as a CSV: {exc}")
        return

    try:
        with st.spinner(f"Classifying {len(raw):,} rows with {clf.name}…"):
            result = classify_frame(clf, raw)
    except MissingColumnsError as err:
        section_head("Batch results")
        extra = " The sky position (alpha and delta) is needed by this model." if clf.uses_sky_position else ""
        st.error(f"Missing required column(s) for {clf.name}: {', '.join(err.missing)}. "
                 f"Found: {', '.join(err.found[:15])}.{extra}")
        return

    table = result.table
    section_head("Batch results", f"{clf.name} · {uploaded.name} · {len(table):,} rows · {result.n_valid:,} classified")

    scored = _scored_rows(result)

    # One card in the model status style: average confidence, the count (and share) of each class, total records
    if result.n_valid:
        valid = table.loc[result.valid]
        average = valid["confidence"].mean() * 100
        counts = valid["predicted_class"].value_counts().reindex(clf.class_names).fillna(0).astype(int)
        total = int(counts.sum())

        def share(cls: str) -> str:
            return f"{counts[cls]:,} ({counts[cls] / total * 100:.1f}%)"

        tiles = [("Average confidence", f"{average:.1f}%", None)]
        tiles += [(CLASS_META[c]["label"], share(c), c) for c in ("STAR", "GALAXY", "QSO") if c in counts.index]
        tiles.append(("Total records", f"{len(table):,}", None))
        with cards_row("results"):
            with st.container(key="card-stats"):
                html("batch_stats.html", tiles=tiles)

    if len(scored) > LARGE_FILE_ROWS:
        note("warn", "If this file is the full original dataset, about 80% of its rows were used "
                     "to train the model, so this score will look better than the honest test result of 98.0% accuracy.")

    # Fixed decimals, as in the data: magnitudes 5, redshift and sky position 6, probabilities 4
    formats = {c: "{:.6f}" if c in ("redshift", "alpha", "delta") else "{:.5f}" for c in table.columns if c in ALL_INPUT_COLS}
    formats.update({c: "{:.4f}" for c in table.columns if c == "confidence" or c.startswith("p_")})
    results_table.show(table.head(500), formats)
    if len(table) > 500:
        st.caption(f"Showing the first 500 of {len(table):,} rows. The download contains all of them.")
    st.download_button("Download all predictions", table.to_csv(index=False).encode(), "predictions.csv", "text/csv")


def _scored_rows(result) -> pd.DataFrame:
    """Classified rows whose file also gives a known class, so the predictions can be scored."""
    if result.true_class is None or "predicted_class" not in result.table:
        return pd.DataFrame(columns=["true_class", "predicted_class"])
    frame = pd.DataFrame({"true_class": result.true_class, "predicted_class": result.table["predicted_class"]})
    return frame[result.valid & frame["true_class"].isin(CLASS_META)]

