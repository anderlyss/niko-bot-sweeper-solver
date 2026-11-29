"""Analytics screen placeholder (Stage 6C)."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.screens import ComingSoonScreen


class AnalyticsScreen(ComingSoonScreen):
    """Charts and plain-language summaries for the imported dataset."""

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(
            context,
            title="Analytics",
            stage="Coming in stage 6C",
            message=(
                "Mine and reward distributions, the payout fit, win rate, and profit per hour "
                "will appear here with the assumptions used for each estimate."
            ),
            parent=parent,
        )
