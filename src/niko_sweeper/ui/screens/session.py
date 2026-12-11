"""Live session screen: manual round log and convergence against the H8-aware target."""

from __future__ import annotations

from datetime import UTC
from decimal import Decimal, InvalidOperation

from PySide6.QtCore import Qt
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.live_session import (
    BET_MAX,
    BET_MIN,
    LIVE_SESSION_FILENAME,
    TARGET_MEAN_NET,
    LiveSessionAction,
    LiveSessionEntry,
    LiveSessionStore,
    summarize,
)

SESSION_COLUMNS = ("Time (UTC)", "Bet", "Payout", "Net", "Action", "Advice", "Followed")
ACTION_OPTIONS: tuple[tuple[str, LiveSessionAction], ...] = (
    ("Cash out", LiveSessionAction.CASH_OUT),
    ("Perfect clear", LiveSessionAction.PERFECT_CLEAR),
    ("Bomb", LiveSessionAction.BOMB),
    ("Other", LiveSessionAction.OTHER),
)
FOLLOWED_OPTIONS: tuple[tuple[str, bool | None], ...] = (
    ("Not set", None),
    ("Followed", True),
    ("Not followed", False),
)
ACTION_LABELS = {action: label for label, action in ACTION_OPTIONS}


def _set_tone(label: QLabel, text: str, tone: str) -> None:
    label.setText(text)
    label.setProperty("tone", tone)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()


def _format_money(value: Decimal) -> str:
    return f"{value:,.2f}"


def _format_signed_money(value: Decimal) -> str:
    return f"{value:+,.2f}"


def _format_followed(value: bool | None) -> str:
    if value is None:
        return "—"
    return "Yes" if value else "No"


def _as_action(value: object) -> LiveSessionAction | None:
    if isinstance(value, LiveSessionAction):
        return value
    if isinstance(value, str):
        try:
            return LiveSessionAction(value)
        except ValueError:
            return None
    return None


def _parse_decimal(text: str, field: str) -> Decimal:
    cleaned = text.strip().replace(",", "").replace(" ", "")
    if not cleaned:
        raise ValueError(f"Enter the {field.lower()}.")
    try:
        value = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"{field} must be a number.") from exc
    if not value.is_finite():
        raise ValueError(f"{field} must be a finite number.")
    return value


class SessionScreen(QWidget):
    """Log live rounds by hand and compare the observed mean with the simulation target."""

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self.store = LiveSessionStore(context.data_dir / LIVE_SESSION_FILENAME)
        self._entries: list[LiveSessionEntry] = []
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 24, 30, 22)
        layout.setSpacing(12)

        title = QLabel("Live session")
        title.setObjectName("Title")
        layout.addWidget(title)
        subtitle = QLabel(
            "Log each live round by hand to compare against the H8-aware 200-particle target of "
            "about +6,375/game. This target is STALE: it is an all-8 benchmark from first click "
            "(3,3), 30,000 bet, 20 games/hour, and soft-edge lambda 0.48, before the 2026-12-10 "
            "return to mixed 8/9-mine boards. Rerun the first-click tournament before treating "
            "it as current. It is model-derived and in-sample, not a guarantee."
        )
        subtitle.setProperty("tone", "muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        layout.addLayout(self._build_summary())
        layout.addWidget(self._build_form())
        layout.addWidget(self._build_table_card(), 1)

    def _build_summary(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        self.games_value, _ = self._summary_card(row, "Games")
        self.mean_value, _ = self._summary_card(row, "Mean net / game")
        self.ci_value, _ = self._summary_card(row, "95% CI / game")
        self.hourly_value, self.hourly_caption = self._summary_card(row, "Net / hour")
        self.delta_value, _ = self._summary_card(
            row,
            f"Delta vs stale legacy target ({_format_money(TARGET_MEAN_NET)}/game)",
        )
        return row

    @staticmethod
    def _summary_card(row: QHBoxLayout, caption: str) -> tuple[QLabel, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)
        caption_label = QLabel(caption)
        caption_label.setProperty("tone", "muted")
        caption_label.setWordWrap(True)
        value_label = QLabel("—")
        value_label.setObjectName("SectionTitle")
        value_label.setWordWrap(True)
        layout.addWidget(caption_label)
        layout.addWidget(value_label)
        row.addWidget(card, 1)
        return value_label, caption_label

    def _build_form(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        heading = QLabel("Log a game")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        hint = QLabel(
            "Enter values exactly as the bot showed them. Net is calculated as payout minus bet; "
            "a bomb pays 0. A partially checked advice box means the advice result is unknown."
        )
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        self.bet_edit = QLineEdit()
        self.bet_edit.setPlaceholderText("e.g. 25000")
        form.addRow("Bet", self.bet_edit)
        self.payout_edit = QLineEdit()
        self.payout_edit.setPlaceholderText("0 for a bomb")
        form.addRow("Payout", self.payout_edit)

        self.action_combo = QComboBox()
        for label, action in ACTION_OPTIONS:
            self.action_combo.addItem(label, action)
        form.addRow("Action", self.action_combo)

        self.advice_edit = QLineEdit()
        self.advice_edit.setPlaceholderText('optional, e.g. "Click (0,3)" or "Cash out"')
        form.addRow("Advice", self.advice_edit)

        self.followed_combo = QComboBox()
        for label, value in FOLLOWED_OPTIONS:
            self.followed_combo.addItem(label, value)
        self.followed_combo.setToolTip(
            "Whether the actual action matched the advice. Not set means unknown."
        )
        form.addRow("Advice followed", self.followed_combo)
        layout.addLayout(form)

        actions = QHBoxLayout()
        self.status_label = QLabel("No games logged yet.")
        self.status_label.setProperty("tone", "muted")
        self.status_label.setWordWrap(True)
        actions.addWidget(self.status_label, 1)

        self.clear_button = QPushButton("Clear session")
        self.clear_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_button.clicked.connect(self._confirm_clear)
        actions.addWidget(self.clear_button)

        self.log_button = QPushButton("Log game")
        self.log_button.setObjectName("PrimaryButton")
        self.log_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.log_button.clicked.connect(self.log_game)
        actions.addWidget(self.log_button)
        layout.addLayout(actions)
        return card

    def _build_table_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        self.empty_label = QLabel(
            "No games logged yet. Record a round above to start measuring convergence."
        )
        self.empty_label.setProperty("tone", "muted")
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label)

        self.table = QTableWidget(0, len(SESSION_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(SESSION_COLUMNS))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        return card

    def showEvent(self, event: QShowEvent) -> None:
        """Reload the log when the screen becomes visible."""
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        """Reload entries from disk and refresh the summary and table."""
        self._entries = self.store.load()
        self._refresh_summary()
        self._refresh_table()

    def _refresh_summary(self) -> None:
        games_per_hour = self.context.preferences.games_per_hour
        summary = summarize(self._entries, games_per_hour=games_per_hour)
        self.hourly_caption.setText(f"Net / hour ({games_per_hour} games/hour)")
        self.games_value.setText(str(summary.games))
        if summary.games == 0:
            for label in (self.mean_value, self.ci_value, self.hourly_value):
                _set_tone(label, "—", "muted")
            _set_tone(self.delta_value, "—", "muted")
            return

        self.mean_value.setText(_format_money(summary.mean_net))
        self.ci_value.setText(
            f"{_format_money(summary.ci_low)} to {_format_money(summary.ci_high)}"
        )
        self.hourly_value.setText(_format_money(summary.net_per_hour))
        tone = "success" if summary.target_delta >= 0 else "warning"
        _set_tone(self.delta_value, _format_signed_money(summary.target_delta), tone)

    def _refresh_table(self) -> None:
        ordered = sorted(self._entries, key=lambda entry: entry.created_at, reverse=True)
        self.table.setRowCount(0)
        if not ordered:
            self.table.setVisible(False)
            self.empty_label.setVisible(True)
            return

        self.empty_label.setVisible(False)
        self.table.setVisible(True)
        for row, entry in enumerate(ordered):
            self.table.insertRow(row)
            values = (
                entry.created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                _format_money(entry.bet),
                _format_money(entry.payout),
                _format_money(entry.net),
                ACTION_LABELS.get(entry.action, entry.action.value),
                entry.advice or "—",
                _format_followed(entry.followed_advice),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column in (1, 2, 3):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.table.setItem(row, column, item)

    def _followed_value(self) -> bool | None:
        value = self.followed_combo.currentData()
        return None if value is None else bool(value)

    def _reset_form(self) -> None:
        self.bet_edit.clear()
        self.payout_edit.clear()
        self.advice_edit.clear()
        self.action_combo.setCurrentIndex(0)
        self.followed_combo.setCurrentIndex(0)

    def _entry_from_form(self) -> LiveSessionEntry:
        try:
            bet = _parse_decimal(self.bet_edit.text(), "Bet")
        except ValueError:
            self.bet_edit.setFocus()
            raise
        if not BET_MIN <= bet <= BET_MAX:
            self.bet_edit.setFocus()
            raise ValueError("Bet must be between 100 and 30,000.")

        try:
            payout = _parse_decimal(self.payout_edit.text(), "Payout")
        except ValueError:
            self.payout_edit.setFocus()
            raise
        if payout < 0:
            self.payout_edit.setFocus()
            raise ValueError("Payout must be zero or greater.")

        action = _as_action(self.action_combo.currentData())
        if action is None:
            raise ValueError("Choose an action.")

        return LiveSessionEntry.model_validate(
            {
                "bet": bet,
                "payout": payout,
                "action": action,
                "advice": self.advice_edit.text().strip() or None,
                "followed_advice": self._followed_value(),
            }
        )

    def log_game(self) -> bool:
        """Validate the form, append one entry, and refresh the view.

        Returns:
            ``True`` when the game was persisted, ``False`` when inline validation or an I/O
            error stopped the write.
        """
        try:
            entry = self._entry_from_form()
        except ValueError as exc:
            self._show_error(str(exc))
            return False

        try:
            self.store.append(entry)
        except OSError as exc:
            self._show_error(f"Could not log the game: {exc}")
            return False

        self._reset_form()
        self.refresh()
        _set_tone(self.status_label, "Logged one game.", "success")
        return True

    def _confirm_clear(self) -> None:
        if not self._entries:
            _set_tone(self.status_label, "Session is already empty.", "muted")
            return
        answer = QMessageBox.question(
            self,
            "Clear session",
            "Remove every logged game from this session? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.clear_session()

    def clear_session(self) -> bool:
        """Clear the persisted log and refresh the view without asking for confirmation.

        Returns:
            ``True`` when the log was cleared, ``False`` on an I/O error.
        """
        try:
            self.store.clear()
        except OSError as exc:
            self._show_error(f"Could not clear the session: {exc}")
            return False
        self.refresh()
        _set_tone(self.status_label, "Session cleared.", "success")
        return True

    def _show_error(self, message: str) -> None:
        _set_tone(self.status_label, message, "error")


__all__ = ["ACTION_LABELS", "ACTION_OPTIONS", "SESSION_COLUMNS", "SessionScreen"]
