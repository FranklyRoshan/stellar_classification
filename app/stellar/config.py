"""Constants taken from main.ipynb, plus file locations."""

from __future__ import annotations

from pathlib import Path

# ---- Locations -------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = ROOT / "templates"
ASSETS_DIR = ROOT / "assets"

# ---- Features (notebook Section 7.2) ----------------------------------------
# Feature set B: five brightness values, four colours and redshift.
# The order is the exact column order the forest was fitted with.
RAW_BANDS = ["u", "g", "r", "i", "z"]
COLOR_PAIRS = [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z")]
COLOR_COLS = [f"{a}_{b}" for a, b in COLOR_PAIRS]
INPUT_COLS = RAW_BANDS + ["redshift"]  # the six inputs every model needs

# Sky position (notebook Section 7.2, Set C): right ascension alpha and declination delta, in degrees.
SKY_COLS = ["alpha", "delta"]
ALL_INPUT_COLS = INPUT_COLS + SKY_COLS  # every raw column any model may need, in canonical order
ALPHA_BOUNDS = (0.0, 360.0)
DELTA_BOUNDS = (-90.0, 90.0)
MEDIAN_SKY = {"alpha": 180.5061, "delta": 23.6349}  # training medians, used for illustrative examples

# Redshift produced by a stellar radial velocity of 300 km/s (notebook Section 6.9): the knee of the symmetric-log transform.
REDSHIFT_LINEAR_THRESHOLD = 300 / 299_792.458

# LabelEncoder order (alphabetical), notebook Section 7.3
DEFAULT_CLASS_NAMES = ["GALAXY", "QSO", "STAR"]

# Cleaning rule of Section 5.2: magnitudes outside this range are non-physical
# (this also catches the -9999 placeholder).
MAG_MIN, MAG_MAX = -30.0, 30.0

# Value ranges seen in the training split (Section 6.1). Used only to warn, never to block.
TRAIN_RANGE = {
    "u": (10.9962, 29.3256), "g": (10.4982, 28.9032), "r": (9.8221, 29.5719),
    "i": (9.4699, 29.8892), "z": (9.6123, 29.3837), "redshift": (-0.0100, 7.0112),
    "u_g": (-6.5124, 11.2414), "g_r": (-12.3186, 13.0500),
    "r_i": (-12.3788, 12.2058), "i_z": (-13.1625, 9.6463),
    "alpha": (0.0117, 359.9998), "delta": (-18.7853, 83.0005),
}

# Below this top probability the verdict is shown with a "close call" note.
CLOSE_CALL_THRESHOLD = 0.75

# ---- Modes (the toggle at the right end of the model tabs) ----
MODE_PRELOADED = "Batch"      # classify a whole CSV file with the selected model
MODE_MANUAL = "Single"       # type one object's values and read the verdict
DEFAULT_MODE = MODE_MANUAL  # the site opens in Single prediction mode

# ---- About tab: the last tab after the five models. It is a page, not a model ----
ABOUT_TAB = "About"

# ---- Display ----------------------------------------------------------------
# "color" is a mid-tone for charts; text and bars use the CSS variable in "var",
# which adapts to light and dark mode (see assets/style.css).
CLASS_META = {
    "STAR": {
        "label": "Star", "color": "#2F55C4", "var": "var(--c-star)", "icon": "star",
        "blurb": "A glowing ball of gas inside our own Milky Way. It looks like a point of light and is "
                 "moving only slowly toward or away from us, so its redshift sits almost exactly at zero.",
    },
    "GALAXY": {
        "label": "Galaxy", "color": "#22C55E", "var": "var(--c-galaxy)", "icon": "galaxy",
        "blurb": "A huge system of billions of stars, gas and dust held together by gravity. In SDSS these "
                 "are typically nearby to moderately distant, with a small to medium redshift.",
    },
    "QSO": {
        "label": "Quasar", "color": "#EF4444", "var": "var(--c-qso)", "icon": "qso",
        "blurb": "The blazing core of a very distant galaxy, powered by a supermassive black hole swallowing "
                 "gas. Quasars are extremely luminous and usually have a high redshift and a blue colour.",
    },
}

# Filter legend shown above the inputs: (band, description, dot colour)
BAND_LEGEND = [
    ("u", "ultraviolet", "#8B5CF6"),
    ("g", "green", "#22C55E"),
    ("r", "red", "#F97316"),
    ("i", "near-infrared", "#DC2626"),
    ("z", "infrared", "#991B1B"),
]
