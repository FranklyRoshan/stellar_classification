"""Screens shown when a model cannot be used."""

import streamlit as st
from markupsafe import Markup

from ..models import SPECS, Unavailable
from ..rendering import card_head, html


def model_missing() -> None:
    """No model file at all was found."""
    html("header.html", title="The trained models were not found", classes=[], rule=True)
    expected = ", ".join(f"`{spec.files[0]}`" for spec in SPECS)
    st.error(
        f"Could not find any model file ({expected}). Put `app.py` in the same folder as your `models/` folder, "
        "or set the environment variable `STELLAR_MODEL_DIR` to the folder that holds the files, then reload."
    )


def model_unavailable(name: str, problem: Unavailable) -> None:
    """The selected model is missing a file or a package. The other tabs keep working."""
    with st.container(key="card-unavailable"):
        card_head(f"{name} is not available yet", problem.reason)
        st.markdown(problem.fix)


def model_load_failed(name: str, exc: Exception) -> None:
    with st.container(key="card-unavailable"):
        card_head(f"{name} could not be loaded", Markup("The file was found, but opening it failed: <code>{}</code>").format(exc))
        st.markdown("This is usually a version mismatch. Install the same scikit-learn (and XGBoost) version the notebook used. "
                    "Each model's summary JSON records it.")
