"""The model status card (fused to the model tabs) and the CSV upload card."""

from __future__ import annotations

import streamlit as st
from markupsafe import Markup

from ..models import Classifier
from ..rendering import card_head, html


def model_card(clf: Classifier) -> None:
    """The model status panel. It sits directly under the active tab, so it does not repeat the model's name."""
    with st.container(key="card-model"):
        html("model_card.html", facts=clf.facts())


def upload_card(clf: Classifier):
    """Draw the upload card and return the uploaded file (or None).

    One horizontal card: the title and the one-line instruction on the left, and on the right a compact dashed drop
    area holding the Upload button and the size note.
    """
    with st.container(key="card-file"):
        columns = ", ".join(clf.inputs)
        card_head(
            "Classify a file",
            Markup("Upload a CSV with the columns {}. Any other columns are ignored, "
                   "so the original <code>star_classification.csv</code> works as is.").format(columns),
        )
        with st.container(key="file-drop"):
            uploaded = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    return uploaded
