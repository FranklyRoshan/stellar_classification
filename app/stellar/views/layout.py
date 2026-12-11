"""A row of equal-height cards that refills the width whatever number of cards it holds."""

from __future__ import annotations

import streamlit as st


def cards_row(name: str):
    """Use as `with cards_row("manual"):` and put the cards (st.container(key="card-...")) inside.

    The widths for each name are set in assets/style.css (rules for .st-key-cards-<name>), and every card in
    the row is stretched to the height of the tallest one.
    """
    return st.container(key=f"cards-{name}")
