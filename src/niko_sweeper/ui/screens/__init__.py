"""Screens for the desktop navigation shell."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from niko_sweeper.ui.app_context import AppContext


class ComingSoonScreen(QWidget):
    """Placeholder page for screens delivered in a later stage."""

    def __init__(
        self,
        _context: AppContext,
        *,
        title: str,
        message: str,
        stage: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(12)

        heading = QLabel(title)
        heading.setObjectName("Title")
        layout.addWidget(heading)

        subtitle = QLabel(stage)
        subtitle.setProperty("tone", "muted")
        layout.addWidget(subtitle)

        card = QFrame()
        card.setObjectName("Card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 20, 22, 20)
        card_layout.setSpacing(8)
        body = QLabel(message)
        body.setWordWrap(True)
        card_layout.addWidget(body)
        layout.addWidget(card)
        layout.addStretch(1)
