"""Title row."""

from ..rendering import html

TITLE = "Stellar classifier"


def render() -> None:
    """Title and class badges. The divider line underneath is drawn by the model tabs."""
    html("header.html", title=TITLE, classes=["STAR", "GALAXY", "QSO"], rule=False)
