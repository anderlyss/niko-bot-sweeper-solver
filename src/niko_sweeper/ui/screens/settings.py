"""Settings screen placeholder (Stage 6D)."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.screens import ComingSoonScreen


class SettingsScreen(ComingSoonScreen):
    """Application preferences: data paths, profiles, theme, and simulation size."""

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(
            context,
            title="Settings",
            stage="Coming in stage 6D",
            message=(
                "Data paths, saved crop profiles, OCR thresholds, theme, games per hour, and "
                "simulation size will be editable here."
            ),
            parent=parent,
        )
