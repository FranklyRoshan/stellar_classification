"""The "Describe the object" card: the inputs for the selected model and the example buttons."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..config import ALPHA_BOUNDS, BAND_LEGEND, DELTA_BOUNDS, MAG_MAX, MAG_MIN, RAW_BANDS
from ..examples import apply_example
from ..models import Classifier
from ..rendering import html

MAG_HELP = "Apparent magnitude in this filter. A smaller number means a brighter object."
REDSHIFT_HELP = (
    "How far the object's light is stretched toward red. Stars are near 0, galaxies are low to "
    "medium, quasars are often high. It comes from a spectrum, so it is required."
)
ALPHA_HELP = "Right ascension: the object's east-west position on the sky, in degrees (0 to 360)."
DELTA_HELP = "Declination: the object's north-south position on the sky, in degrees (-90 to 90)."


def _field(name: str) -> None:
    if name in RAW_BANDS:
        st.number_input(name, MAG_MIN, MAG_MAX, key=name, step=0.1, format="%.5f", help=MAG_HELP)
    elif name == "redshift":
        st.number_input("redshift", -1.0, 12.0, key="redshift", step=0.01, format="%.6f", help=REDSHIFT_HELP)
    elif name == "alpha":
        st.number_input("alpha (RA)", *ALPHA_BOUNDS, key="alpha", step=0.1, format="%.5f", help=ALPHA_HELP)
    else:
        st.number_input("delta (Dec)", *DELTA_BOUNDS, key="delta", step=0.1, format="%.5f", help=DELTA_HELP)


def render(clf: Classifier, test_examples: pd.DataFrame | None) -> None:
    """A square-ish card: the inputs in a grid (3 per row), then the example buttons in ONE row underneath.

    The card is stretched to the height of the Verdict card next to it. assets/style.css spreads its three blocks
    (heading, inputs, examples) over that height, so there is never an empty strip at the bottom.
    """
    with st.container(key="card-input"):
        html(
            "input_head.html", title="Describe the object", bands=BAND_LEGEND,
            desc="Brightness in five filters (a smaller number means brighter) and the redshift measured from its spectrum.",
        )

        # u g r / i z redshift (+ alpha, delta for the models trained with the sky position: 4 per row instead of 3)
        fields = [*RAW_BANDS, "redshift"] + (["alpha", "delta"] if clf.uses_sky_position else [])
        with st.container(key=f"input-grid-{4 if clf.uses_sky_position else 3}"):
            for name in fields:
                _field(name)
            if clf.uses_sky_position:  # spans the whole grid width, under the boxes
                st.caption(f"{clf.name} also uses the object's position on the sky, in degrees.")

        # Example block: the title and hint, then the three buttons sharing one row
        if test_examples is not None:
            hint = "Examples are random real objects from the held-out test set."
        else:
            hint = "Galaxy examples are real SDSS17 rows. Star and quasar values are typical, not catalogue objects."
        with st.container(key="input-examples"):
            html("example_hint.html", title="Try an example", hint=hint)
            star, galaxy, quasar = st.columns(3)
            star.button("A star", on_click=apply_example, args=("STAR", test_examples), width="stretch")
            galaxy.button("A galaxy", on_click=apply_example, args=("GALAXY", test_examples), width="stretch")
            quasar.button("A quasar", on_click=apply_example, args=("QSO", test_examples), width="stretch")
