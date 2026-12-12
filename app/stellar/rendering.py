"""Loads the HTML/Markdown templates in templates/ and the CSS in assets/ and sends them to Streamlit."""

from __future__ import annotations

from functools import lru_cache

import streamlit as st
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

from .config import ASSETS_DIR, CLASS_META, TEMPLATES_DIR

_env = Environment(
    loader=FileSystemLoader(TEMPLATES_DIR),
    autoescape=select_autoescape(["html"]),  # values in .html templates are escaped; .md templates are not
    trim_blocks=True,
    lstrip_blocks=True,
)


@lru_cache(maxsize=None)
def _svg(name: str) -> str:
    return (ASSETS_DIR / "icons" / f"{name}.svg").read_text().strip()


def icon(cls: str, size: int = 18) -> Markup:
    """Inline icon for STAR / GALAXY / QSO, coloured with the class colour (adapts to light/dark)."""
    meta = CLASS_META[cls]
    return Markup(f'<span class="ico" style="color:{meta["var"]};font-size:{size}px">{_svg(meta["icon"])}</span>')


_env.globals.update(icon=icon, CLASS_META=CLASS_META)


def _flatten(html: str) -> str:
    """Join lines so Markdown never sees blank lines or indented text inside an HTML block."""
    return " ".join(line.strip() for line in html.splitlines() if line.strip())


def render_html(template: str, **context) -> str:
    return _flatten(_env.get_template(template).render(**context))


def render_text(template: str, **context) -> str:
    return _env.get_template(template).render(**context)


def html(template: str, **context) -> None:
    """Render templates/<template> and show it on the page."""
    st.markdown(render_html(template, **context), unsafe_allow_html=True)


def note(kind: str, body: str | Markup) -> None:
    """A small left-bordered note. kind is '', 'ok' or 'warn'. Pass dynamic text escaped (or as Markup)."""
    html("note.html", kind=kind, body=body)


def card_head(title: str, desc: str | Markup = "") -> None:
    html("card_head.html", title=title, desc=desc)


def section_head(title: str, meta: str = "") -> None:
    html("section_head.html", title=title, meta=meta)


def inject_css() -> None:
    css = (ASSETS_DIR / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
