"""Tables with banded (alternating) rows.

Streamlit draws data tables on a canvas, so CSS cannot reach them; the shading is applied through the pandas
styler instead. A translucent grey is used because it reads on both the pure black and the pure white theme.
"""

from __future__ import annotations

import pandas as pd

STRIPE = "background-color: rgba(128, 128, 128, 0.20)"


def striped(df: pd.DataFrame, decimals: int = 4, formats: dict | None = None):
    """A styler for st.dataframe: every second row shaded, floats shown with fixed decimals, gaps shown as a dash."""

    def shade(frame: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
        styles.iloc[1::2, :] = STRIPE
        return styles

    return df.style.apply(shade, axis=None).format(formats, precision=decimals, na_rep="–", thousands=",")
