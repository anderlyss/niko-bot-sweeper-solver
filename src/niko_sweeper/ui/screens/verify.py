"""Verify screen: compare each source frame with its detected board side by side."""

from __future__ import annotations

from uuid import UUID

from pydantic import ValidationError
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut, QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy.exc import SQLAlchemyError

from niko_sweeper.domain.board import Board
from niko_sweeper.domain.enums import CellState
from niko_sweeper.domain.game import Game
from niko_sweeper.storage import CropProfileRecord, RecordNotFoundError
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.game_services import GameFrameService, apply_review
from niko_sweeper.ui.widgets.board_editor import BoardEditor
from niko_sweeper.ui.widgets.frame_preview import FramePreview


def _set_tone(label: QLabel, text: str, tone: str) -> None:
    label.setText(text)
    label.setProperty("tone", tone)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()


def _format_money(value: object | None) -> str:
    return "unknown" if value is None else format(value, "f")


def _board_complete(board: Board) -> bool:
    """Return whether every cell is resolved, so the round can be verified as-is."""
    return not any(cell.state is CellState.HIDDEN for cell in board.cells)


def _error_message(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        details = exc.errors()
        if details:
            return str(details[0].get("msg", exc))
    return str(exc)


class VerifyScreen(QWidget):
    """Step through imported boards, confirm matches, and hand fixes to Review.

    Navigation wraps around: :meth:`next_game` past the last visible board selects the first
    and :meth:`previous_game` before the first selects the last. The default view hides boards
    already marked reviewed; the ``Only unverified`` checkbox reveals every board.

    Signals:
        reviewRequested: Emitted with the current game's UUID when the user asks for a fix.
            The screen does not mutate the game; the main window opens the Review editor.
    """

    reviewRequested = Signal(object)

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self._games: list[Game] = []
        self._visible_games: list[Game] = []
        self._games_by_id: dict[UUID, Game] = {}
        self._current: Game | None = None
        self._shortcuts: list[QShortcut] = []
        self._frame_service = GameFrameService(profile_loader=self._load_profile)
        self._build_ui()
        self._install_shortcuts()
        self.refresh()

    @property
    def current_game(self) -> Game | None:
        """Return the board shown right now, or ``None`` when the view is empty."""
        return self._current

    @property
    def visible_games(self) -> list[Game]:
        """Return the games currently in the navigation order."""
        return list(self._visible_games)

    @property
    def verified_count(self) -> int:
        """Return how many loaded games are marked reviewed by a user."""
        return sum(1 for game in self._games if game.provenance.reviewed_by_user)

    @property
    def total_count(self) -> int:
        """Return how many games are loaded, regardless of the filter."""
        return len(self._games)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 24, 30, 22)
        layout.setSpacing(12)

        title = QLabel("Verify boards")
        title.setObjectName("Title")
        layout.addWidget(title)
        subtitle = QLabel(
            "Compare the source frame with the detected board. Matches marks the board "
            "reviewed; Needs fix opens it in the Review editor."
        )
        subtitle.setProperty("tone", "muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        layout.addLayout(self._build_toolbar())

        self.empty_label = QLabel()
        self.empty_label.setProperty("tone", "muted")
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_frame_card())
        splitter.addWidget(self._build_board_card())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([520, 620])
        layout.addWidget(splitter, 1)
        layout.addWidget(self._build_footer())

    def _build_toolbar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.only_unverified_checkbox = QCheckBox("Only unverified")
        self.only_unverified_checkbox.setChecked(True)
        self.only_unverified_checkbox.setToolTip(
            "Hide boards already marked reviewed; turn off to browse every board."
        )
        self.only_unverified_checkbox.toggled.connect(self._on_filter_toggled)
        row.addWidget(self.only_unverified_checkbox)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        row.addWidget(self.refresh_button)

        row.addStretch(1)
        self.progress_label = QLabel()
        self.progress_label.setProperty("tone", "muted")
        row.addWidget(self.progress_label)
        self.position_label = QLabel()
        self.position_label.setProperty("tone", "muted")
        row.addWidget(self.position_label)
        return row

    def _build_frame_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        heading = QLabel("Source frame")
        heading.setObjectName("SectionTitle")
        heading.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        layout.addWidget(heading)
        self.frame_preview = FramePreview("Select a board to load its source frame.")
        self.frame_preview.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.frame_preview)
        self.frame_status_label = QLabel("No frame loaded.")
        self.frame_status_label.setProperty("tone", "muted")
        self.frame_status_label.setWordWrap(True)
        self.frame_status_label.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        layout.addWidget(self.frame_status_label)
        return card

    def _build_board_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QHBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(16)

        board_column = QVBoxLayout()
        board_column.setSpacing(8)
        heading = QLabel("Detected board")
        heading.setObjectName("SectionTitle")
        board_column.addWidget(heading)
        self.board_editor = BoardEditor(read_only=True)
        board_column.addWidget(self.board_editor)
        board_column.addStretch(1)
        layout.addLayout(board_column, 1)
        layout.addWidget(self._build_info_panel())
        return card

    def _build_info_panel(self) -> QWidget:
        panel = QWidget()
        layout = QFormLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(10)
        layout.setVerticalSpacing(6)
        self.player_label = QLabel("—")
        self.bet_label = QLabel("—")
        self.payout_label = QLabel("—")
        self.outcome_label = QLabel("—")
        self.confidence_label = QLabel("—")
        self.frame_time_label = QLabel("—")
        self.reviewed_label = QLabel("—")
        layout.addRow("Player", self.player_label)
        layout.addRow("Bet", self.bet_label)
        layout.addRow("Payout", self.payout_label)
        layout.addRow("Outcome", self.outcome_label)
        layout.addRow("Confidence", self.confidence_label)
        layout.addRow("Frame time", self.frame_time_label)
        layout.addRow("Reviewed", self.reviewed_label)
        return panel

    def _build_footer(self) -> QWidget:
        footer = QFrame()
        footer.setObjectName("Card")
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(12)

        self.status_label = QLabel("Select a board to compare.")
        self.status_label.setWordWrap(True)
        self.status_label.setProperty("tone", "muted")
        layout.addWidget(self.status_label, 1)

        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(self.previous_game)
        layout.addWidget(self.previous_button)

        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self.next_game)
        layout.addWidget(self.next_button)

        self.fix_button = QPushButton("Needs fix")
        self.fix_button.clicked.connect(self.request_fix)
        layout.addWidget(self.fix_button)

        self.verify_button = QPushButton("Matches — verify")
        self.verify_button.setObjectName("PrimaryButton")
        self.verify_button.clicked.connect(self.verify_current)
        layout.addWidget(self.verify_button)
        return footer

    def _install_shortcuts(self) -> None:
        bindings = (
            (QKeySequence(Qt.Key.Key_Left), self.previous_game),
            (QKeySequence(Qt.Key.Key_Right), self.next_game),
            (QKeySequence(Qt.Key.Key_Space), self.verify_current),
            (QKeySequence(Qt.Key.Key_F), self.request_fix),
        )
        for sequence, slot in bindings:
            shortcut = QShortcut(sequence, self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
            self._shortcuts.append(shortcut)

    def _load_profile(self, profile_id: int) -> CropProfileRecord | None:
        try:
            with self.context.repository() as repository:
                return repository.get_crop_profile(profile_id)
        except (OSError, ValueError, RecordNotFoundError, SQLAlchemyError):
            return None

    def refresh(self, select_id: UUID | None = None) -> None:
        """Reload games from storage and rebuild the visible navigation list.

        Args:
            select_id: Game to keep selected after reloading. When omitted, the current game
                is preserved so a background change never silently loses the user's position.
        """
        preferred = (
            select_id
            if select_id is not None
            else (self._current.id if self._current is not None else None)
        )
        self._load_games()
        self._populate(preferred)

    def _load_games(self) -> None:
        database_path = self.context.database_path
        if database_path is not None and not database_path.exists():
            self._games = []
            self._games_by_id = {}
            return
        try:
            with self.context.repository() as repository:
                games = repository.list_games()
        except (OSError, ValueError, SQLAlchemyError) as exc:
            self._games = []
            self._games_by_id = {}
            _set_tone(self.status_label, f"Games are unavailable: {exc}", "error")
            return
        self._games = sorted(games, key=lambda game: (game.created_at, str(game.id)))
        self._games_by_id = {game.id: game for game in self._games}

    def _populate(self, preferred: UUID | None) -> None:
        self._visible_games = [
            game
            for game in self._games
            if not self.only_unverified_checkbox.isChecked() or not game.provenance.reviewed_by_user
        ]
        target = self._game_for(preferred)
        if target is None and self._visible_games:
            target = self._visible_games[0]
        if target is None:
            self._clear_detail()
        else:
            self._set_game(target)
        self._update_progress()
        self._update_empty_state()
        self._update_actions()

    def _game_for(self, game_id: UUID | None) -> Game | None:
        if game_id is None:
            return None
        for game in self._visible_games:
            if game.id == game_id:
                return game
        return None

    def _index_of_current(self) -> int | None:
        if self._current is None:
            return None
        for index, game in enumerate(self._visible_games):
            if game.id == self._current.id:
                return index
        return None

    def _on_filter_toggled(self, _checked: bool) -> None:
        self._populate(self._current.id if self._current is not None else None)

    def select_game(self, game_id: UUID) -> None:
        """Select a visible game by id; silently ignore ids hidden by the filter."""
        game = self._game_for(game_id) or self._games_by_id.get(game_id)
        if game is None or game not in self._visible_games:
            return
        self._set_game(game)
        self._update_progress()
        self._update_actions()

    def next_game(self) -> None:
        """Select the next visible board, wrapping to the first after the last."""
        if not self._visible_games:
            return
        index = self._index_of_current()
        target = 0 if index is None else (index + 1) % len(self._visible_games)
        self._set_game(self._visible_games[target])
        self._update_progress()
        self._update_actions()

    def previous_game(self) -> None:
        """Select the previous visible board, wrapping to the last before the first."""
        if not self._visible_games:
            return
        index = self._index_of_current()
        target = (
            len(self._visible_games) - 1
            if index is None
            else (index - 1) % len(self._visible_games)
        )
        self._set_game(self._visible_games[target])
        self._update_progress()
        self._update_actions()

    def verify_current(self) -> None:
        """Mark the current board as matched, then advance to the next board."""
        game = self._current
        if game is None:
            _set_tone(self.status_label, "Select a board before verifying.", "warning")
            return
        if not _board_complete(game.board):
            _set_tone(
                self.status_label,
                "The board is incomplete; open Review to finish it before verifying.",
                "warning",
            )
            return
        previous_visible = list(self._visible_games)
        index = self._index_of_current()
        try:
            edited = apply_review(
                game,
                player=game.player,
                bet=game.bet,
                payout=game.payout,
                outcome=game.outcome,
                notes=game.notes,
                board=game.board,
            )
            with self.context.repository() as repository:
                repository.update_game(edited)
        except (OSError, ValueError, SQLAlchemyError, ValidationError) as exc:
            _set_tone(self.status_label, f"Could not verify: {_error_message(exc)}", "error")
            return

        next_id: UUID | None = None
        if len(previous_visible) > 1:
            base = 0 if index is None else index
            candidate = previous_visible[(base + 1) % len(previous_visible)].id
            if candidate != game.id:
                next_id = candidate
        self.refresh(select_id=next_id)
        _set_tone(self.status_label, "Marked as verified.", "success")

    def request_fix(self) -> None:
        """Ask the main window to open the current board in Review without mutating it."""
        game = self._current
        if game is None:
            _set_tone(self.status_label, "Select a board before requesting a fix.", "warning")
            return
        self.reviewRequested.emit(game.id)
        _set_tone(self.status_label, "Opening this board in Review.", "muted")

    def _set_game(self, game: Game) -> None:
        self._current = game
        self.board_editor.select(None)
        self.board_editor.set_board(game.board)
        self.player_label.setText(game.player or "unknown")
        self.bet_label.setText(_format_money(game.bet))
        self.payout_label.setText(_format_money(game.payout))
        self.outcome_label.setText(game.outcome.value.capitalize())
        self.confidence_label.setText(f"{game.confidence:.0%}")
        frame_time = game.provenance.frame_time_sec
        self.frame_time_label.setText(
            "not recorded" if frame_time is None else f"{frame_time:.2f} s"
        )
        self.reviewed_label.setText("yes" if game.provenance.reviewed_by_user else "no")
        self._load_frame(game)
        _set_tone(self.status_label, "Compare the frame with the detected board.", "muted")

    def _clear_detail(self) -> None:
        self._current = None
        self.board_editor.select(None)
        self.board_editor.set_board(None)
        for label in (
            self.player_label,
            self.bet_label,
            self.payout_label,
            self.outcome_label,
            self.confidence_label,
            self.frame_time_label,
            self.reviewed_label,
        ):
            label.setText("—")
        self.frame_preview.set_placeholder("Select a board to load its source frame.")
        _set_tone(self.frame_status_label, "No frame loaded.", "muted")
        _set_tone(self.status_label, "No board selected.", "muted")

    def _load_frame(self, game: Game) -> None:
        lookup = self._frame_service.load(game)
        if lookup.frame is not None:
            self.frame_preview.set_image(lookup.frame.image)
            _set_tone(
                self.frame_status_label,
                f"Source frame at {lookup.frame.time_sec:.2f} s.",
                "success",
            )
            return
        reason = " ".join(lookup.warnings) or "No frame is available for this game."
        self.frame_preview.set_placeholder(f"No frame preview available.\n{reason}")
        _set_tone(self.frame_status_label, reason, "warning")

    def _update_progress(self) -> None:
        self.progress_label.setText(f"{self.verified_count} / {self.total_count} verified")
        index = self._index_of_current()
        if index is None:
            self.position_label.setText("No board selected")
        else:
            self.position_label.setText(f"Board {index + 1} / {len(self._visible_games)}")

    def _update_empty_state(self) -> None:
        if self._visible_games:
            self.empty_label.setVisible(False)
            return
        self.empty_label.setVisible(True)
        if not self._games:
            text = "No games yet. Import a recording first."
        elif self.only_unverified_checkbox.isChecked() and self.verified_count == self.total_count:
            text = "All boards verified. Turn off Only unverified to browse them again."
        elif self.only_unverified_checkbox.isChecked():
            text = "No unverified boards in this view. Turn off Only unverified to browse all."
        else:
            text = "No boards to show."
        _set_tone(self.empty_label, text, "muted")

    def _update_actions(self) -> None:
        current = self._current
        has_game = current is not None
        self.previous_button.setEnabled(has_game)
        self.next_button.setEnabled(has_game)
        self.fix_button.setEnabled(has_game)
        self.verify_button.setEnabled(current is not None and _board_complete(current.board))

    def showEvent(self, event: QShowEvent) -> None:
        """Refresh when the screen becomes visible so Review changes are reflected."""
        super().showEvent(event)
        self.refresh()
