"""The batch results table, drawn as HTML so the predicted class can be a coloured badge.

Streamlit's own data table is a canvas: it cannot colour text inside a rounded badge. This table keeps the
essentials (sticky header, banded rows, scrolling, fixed decimals) and the badge look comes from assets/style.css
(.cls-STAR, .cls-GALAXY, .cls-QSO), using the same class colours as the verdict card.
"""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from .config import CLASS_META
from .rendering import icon


def _cell(column: str, value, formats: dict[str, str]) -> str:
    if column == "predicted_class" and value in CLASS_META:
        return f'<td class="t"><span class="cls cls-{value}">{icon(value, 15)}{escape(CLASS_META[value]["label"])}</span></td>'
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "<td>–</td>"
    if isinstance(value, float):
        return f"<td>{formats.get(column, '{:.4f}').format(value)}</td>"
    if isinstance(value, int):
        return f"<td>{value:,}</td>"
    return f'<td class="t">{escape(str(value))}</td>'


def show(frame: pd.DataFrame, formats: dict[str, str]) -> None:
    head = "".join(f'<th class="{"t" if not pd.api.types.is_numeric_dtype(frame[c]) else ""}">{escape(str(c))}</th>' for c in frame.columns)
    rows = "".join(
        "<tr>" + "".join(_cell(c, v, formats) for c, v in zip(frame.columns, record)) + "</tr>"
        for record in frame.itertuples(index=False, name=None)
    )
    st.markdown(f'<div class="results-wrap"><table class="results"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>',
                unsafe_allow_html=True)
