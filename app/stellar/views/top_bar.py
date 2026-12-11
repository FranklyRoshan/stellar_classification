"""The line under the title: model tabs on the left, the Single / Batch toggle on the right."""

from __future__ import annotations

import streamlit as st

from . import mode_toggle, model_tabs


def render() -> tuple[str, str]:
    """Returns (selected model name, active mode)."""
    with st.container(key="top-bar"):
        model = model_tabs.render()
        mode = mode_toggle.render()
    return model, mode
