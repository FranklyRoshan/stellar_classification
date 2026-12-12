"""The skeleton page shown while the app starts for the first time (instead of loading text)."""

from __future__ import annotations

import streamlit as st

from .. import examples
from ..config import DEFAULT_MODE, MODE_MANUAL
from ..models import DEFAULT_MODEL, check_available, find_model_dir, load_classifier
from ..rendering import render_html

_BOOTED = "_booted"  # set once the first load of a browser session is done


def show():
    """Draw the skeleton in a placeholder and return it, or return None when this session has already started."""
    if st.session_state.get(_BOOTED):
        return None
    slot = st.empty()
    single = st.session_state.get("mode_choice", DEFAULT_MODE) == MODE_MANUAL
    slot.markdown(render_html("skeleton.html", single=single), unsafe_allow_html=True)
    return slot


def finish(slot) -> None:
    """Load the starting model and the example rows while the skeleton is on screen, then remove the skeleton.

    Problems are not reported here: the normal page below shows them with the usual messages.
    """
    if slot is None:
        return
    try:
        model_dir = find_model_dir()
        if model_dir is not None:
            name = st.session_state.get("model_choice") or DEFAULT_MODEL
            if check_available(name, model_dir) is None:
                load_classifier(name, str(model_dir))
            examples.load_test_examples(str(model_dir))
    except Exception:
        pass
    slot.empty()
    st.session_state[_BOOTED] = True
