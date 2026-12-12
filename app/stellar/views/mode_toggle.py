"""The "Prediction type" Single / Batch toggle, at the right end of the model tab line."""

from __future__ import annotations

import streamlit as st

from ..config import DEFAULT_MODE, MODE_MANUAL, MODE_PRELOADED

_ICONS = {MODE_MANUAL: ":material/edit:", MODE_PRELOADED: ":material/upload_file:"}


def render(hidden: bool = False) -> str:
    """Draw the toggle and return the active mode (Single until the user switches).

    hidden=True (About tab) keeps the widget on the page but hides it with CSS, so the chosen mode is remembered.
    """
    options = dict(
        label="Prediction type", options=[MODE_MANUAL, MODE_PRELOADED], selection_mode="single", default=DEFAULT_MODE,
        key="mode_choice", label_visibility="collapsed", format_func=lambda m: f"{_ICONS[m]} {m}",
    )
    with st.container(key="mode-toggle"):
        marker = '<span class="mode-hidden"></span>' if hidden else ""
        st.markdown(f'{marker}<span class="mode-label">Prediction type</span>', unsafe_allow_html=True)
        try:
            choice = st.segmented_control(**options, required=True)
        except TypeError:  # older Streamlit without `required`
            choice = st.segmented_control(**options)

    if choice is None:  # only possible without `required`: keep the previous mode
        choice = st.session_state.get("_last_mode", DEFAULT_MODE)
    st.session_state["_last_mode"] = choice
    return choice
