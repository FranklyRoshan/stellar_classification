"""
Stellar classifier: is it a Star, a Galaxy or a Quasar?

Streamlit front end for the five models trained in main.ipynb (Random Forest, XGBoost, MLP, KNN,
Logistic Regression). The Random Forest scored best and is selected by default.
Run with:  streamlit run app.py

Layout of the project
  app.py              this file: page setup and the order of the sections
  stellar/            Python code (models, features, validation, one view per section)
  templates/          HTML and Markdown templates (Jinja)
  assets/             style.css and the class icons
  .streamlit/         theme: pure black in dark mode, pure white in light mode
  models/             the saved models from the notebook (not part of the code)
"""

# python -m streamlit run app.py

import pandas as pd
import streamlit as st

from stellar import examples, models
from stellar.config import ABOUT_TAB, MODE_MANUAL
from stellar.rendering import html, inject_css, note
from stellar.views import about, batch, errors, header, input_card, side_cards, skeleton, top_bar, verdict_card
from stellar.views.layout import cards_row

st.set_page_config(
    page_title="Stellar classifier | SDSS17",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

# ---- First launch: show a skeleton of the page while the starting model loads, then swap in the real page ----
skeleton.finish(skeleton.show())

# ---- Find the saved models (or explain what is missing) --------------------
model_dir = models.find_model_dir()
if model_dir is None:
    errors.model_missing()
    st.stop()

# ---- Title, then ONE panel: the model tabs (with the Single / Batch toggle) fused to the model status card ------
header.render()

clf = None
with st.container(key="model-panel"):
    selected, mode = top_bar.render()

    if selected == ABOUT_TAB:
        # ---- About tab: a page of its own, no model to load ------------------------------------------------
        about.render()
    else:
        # ---- Load the selected model ------------------------------------------------------------------------
        problem = models.check_available(selected, model_dir)
        if problem:
            errors.model_unavailable(selected, problem)
        else:
            try:
                clf = models.load_classifier(selected, str(model_dir))
            except Exception as exc:  # unpickling problems, usually a library version mismatch
                errors.model_load_failed(selected, exc)

        if clf is not None:
            side_cards.model_card(clf)

if selected == ABOUT_TAB:
    html("footer.html")
    st.stop()

# ---- Page body --------------------------------------------------------------
examples.init_state()

if clf is not None:
    test_examples = examples.load_test_examples(str(model_dir))

    if mode == MODE_MANUAL:
        # Describe the object | Verdict: two cards of the same size side by side, under the model panel.
        # The verdict reads the inputs from session_state, which Streamlit has already updated from the boxes
        # (and from the example buttons) before the script starts, so the verdict can be drawn after the input card.
        with cards_row("manual"):
            row = examples.current_row()
            probs = clf.predict_proba(pd.DataFrame([row])).iloc[0]
            input_card.render(clf, test_examples)
            verdict_card.render(clf, probs, row)
    else:
        # Classify a file: one card under the model panel
        with cards_row("preloaded"):
            uploaded = side_cards.upload_card(clf)
        if uploaded is not None:
            batch.render(clf, uploaded)

    mismatch = clf.sklearn_mismatch()
    if mismatch:
        trained, running = mismatch
        note("warn", f"The model was trained with scikit-learn {trained}, but this app runs {running}. "
                     "If predictions look odd, install the matching version.")

html("footer.html")
