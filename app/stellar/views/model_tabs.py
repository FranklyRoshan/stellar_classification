"""The five model tabs, shown on the divider line under the title."""

from __future__ import annotations

import streamlit as st

from ..models import DEFAULT_MODEL, TAB_ORDER


def render() -> str:
    """Draw the tabs and return the name of the selected model (Random Forest until the user picks another)."""
    options = dict(
        label="Model", options=TAB_ORDER, selection_mode="single", default=DEFAULT_MODEL,
        key="model_choice", label_visibility="collapsed",
    )
    with st.container(key="model-tabs"):
        try:
            choice = st.segmented_control(**options, required=True)  # required: the active tab cannot be switched off
        except TypeError:  # older Streamlit without `required`
            choice = st.segmented_control(**options)

    if choice is None:  # only possible without `required`: keep the previous model
        choice = st.session_state.get("_last_model", DEFAULT_MODEL)
    st.session_state["_last_model"] = choice
    return choice
