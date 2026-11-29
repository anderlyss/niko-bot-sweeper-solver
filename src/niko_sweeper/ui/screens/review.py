"""Review screen placeholder (Stage 6B)."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.screens import ComingSoonScreen


class ReviewScreen(ComingSoonScreen):
    """Queue for checking and correcting low-confidence imported rounds."""

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(
            context,
            title="Review",
            stage="Coming in stage 6B",
            message=(
                "Low-confidence boards will wait here for a quick check. You will be able to "
                "edit the board and outcome, and every correction will be kept in an audit log."
            ),
            parent=parent,
        )
