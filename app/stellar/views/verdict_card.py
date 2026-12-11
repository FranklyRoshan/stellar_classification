"""The Verdict card: the verdict box, the probability bars and the notes, stacked top to bottom."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from markupsafe import Markup

from ..config import CLASS_META, CLOSE_CALL_THRESHOLD
from ..models import Classifier
from ..rendering import card_head, html, note
from ..validation import range_warnings


def render(clf: Classifier, probs: pd.Series, row: dict[str, float]) -> None:
    top = probs.idxmax()
    ranked = probs.sort_values(ascending=False).index

    with st.container(key="card-verdict"):
        card_head("Verdict", f"What the {clf.name} model thinks this object is.")
        with st.container(key="verdict-body"):  # the verdict box grows to fill the card; the probabilities and notes sit below it
            html("verdict.html", cls=top, meta=CLASS_META[top], pct=probs[top] * 100)
            with st.container(key="verdict-side"):
                # When the inputs still match a loaded example, compare the verdict with its catalogue label.
                true_label = st.session_state.get("true_label")
                if true_label and row == st.session_state.get("example_vals"):
                    agrees = true_label == top
                    verdict = "agrees." if agrees else "disagrees. The model is about 98% accurate, not perfect."
                    note("ok" if agrees else "warn",
                         Markup("Catalogue label for this example: <b>{}</b>. The model {}").format(CLASS_META[true_label]["label"], verdict))

                html("prob_bars.html", rows=[(cls, probs[cls] * 100) for cls in ranked])

                if probs.max() < CLOSE_CALL_THRESHOLD:
                    second = probs.drop(top).idxmax()
                    note("warn", f"Close call. The forest is split between {CLASS_META[top]['label']} and "
                                 f"{CLASS_META[second]['label']}, so treat this result with care.")

                for warning in range_warnings(row, clf):
                    note("warn", warning)
