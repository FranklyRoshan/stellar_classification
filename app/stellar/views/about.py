"""The About tab: what the project is, the data, the feature sets, and the test-set results."""

from __future__ import annotations

import streamlit as st

from ..notebook_results import BEST_MODEL, LEADERBOARD, PER_CLASS
from ..rendering import html


def render() -> None:
    """One card fused to the About tab. The result tables come from notebook_results.py, so they stay in sync."""
    hardest = PER_CLASS.loc[PER_CLASS["F1"].idxmin()]
    easiest = PER_CLASS.loc[PER_CLASS["F1"].idxmax()]
    with st.container(key="card-about"):
        html(
            "about.html",
            leaderboard=LEADERBOARD.to_dict("records"),
            per_class=PER_CLASS.to_dict("records"),
            best=BEST_MODEL,
            hardest=hardest.to_dict(),
            easiest=easiest.to_dict(),
        )
