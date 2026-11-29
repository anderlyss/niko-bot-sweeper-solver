"""Solver screen placeholder (Stage 6C)."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.screens import ComingSoonScreen


class SolverScreen(ComingSoonScreen):
    """Interactive board solver with safe-cell probabilities and EV."""

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(
            context,
            title="Solver",
            stage="Coming in stage 6C",
            message=(
                "Paste a screenshot or enter cell numbers by hand, then see safe cells, mine "
                "probabilities, and the best next click."
            ),
            parent=parent,
        )
