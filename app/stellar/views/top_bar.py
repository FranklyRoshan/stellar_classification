"""The line under the title: model tabs and About on the left, the Single / Batch toggle on the right (not on About)."""

from __future__ import annotations

import streamlit as st

from ..config import ABOUT_TAB
from . import mode_toggle, model_tabs


def render() -> tuple[str, str]:
    """Returns (selected tab, active mode). The selected tab is a model name or ABOUT_TAB."""
    with st.container(key="top-bar"):
        model = model_tabs.render()
        mode = mode_toggle.render(hidden=(model == ABOUT_TAB))
    return model, mode
