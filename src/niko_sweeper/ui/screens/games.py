"""Games screen placeholder (Stage 6B)."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.screens import ComingSoonScreen


class GamesScreen(ComingSoonScreen):
    """Browse, filter, inspect, and export imported games."""

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(
            context,
            title="Games",
            stage="Coming in stage 6B",
            message=(
                "A sortable table of every imported round is on the way, with filters, a "
                "detail panel, and JSONL or Parquet export."
            ),
            parent=parent,
        )
