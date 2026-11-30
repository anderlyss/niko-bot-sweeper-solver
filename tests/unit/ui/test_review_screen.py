from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QApplication, QComboBox, QScrollArea, QSizePolicy
from pytestqt.qtbot import QtBot

from niko_sweeper.domain.board import Board, Cell
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.ingest.frames import FrameSample
from niko_sweeper.storage.repository import CropProfileRecord
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.game_services import GameFrameService
from niko_sweeper.ui.main_window import MainWindow
from niko_sweeper.ui.preferences import UserPreferences
from niko_sweeper.ui.screens.review import ReviewScreen
from niko_sweeper.ui.theme import Theme, ThemeManager

pytestmark = pytest.mark.ui


def _select_combo(combo: QComboBox, value: object) -> None:
    for index in range(combo.count()):
        if combo.itemData(index) == value:
            combo.setCurrentIndex(index)
            return
    raise AssertionError(f"value {value!r} is not in the combo")


def _game_id_for(context: AppContext, player: str) -> str:
    with context.repository() as repository:
        game = next(game for game in repository.list_games() if game.player == player)
        return str(game.id)


def test_review_queue_shows_low_confidence_then_all(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = ReviewScreen(seeded_context)
    qtbot.addWidget(screen)

    assert screen.queue_table.rowCount() == 1
    assert screen.queue_table.item(0, 0).text() == "alice"

    screen.show_all_checkbox.setChecked(True)

    assert screen.queue_table.rowCount() == 2
    assert screen.queue_table.item(0, 0).text() == "alice"
    assert screen.queue_table.item(1, 0).text() == "bob"


def test_review_selects_game_and_loads_detail(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = ReviewScreen(seeded_context)
    qtbot.addWidget(screen)
    screen.show_all_checkbox.setChecked(True)
    bob_id = _game_id_for(seeded_context, "bob")

    screen.select_game(UUID(bob_id))

    assert screen.player_edit.text() == "bob"
    assert screen.bet_edit.text() == "100.00"
    assert screen.payout_edit.text() == "180.00"
    assert screen.outcome_combo.currentText() == "Win"
    assert screen.end_reason_label.text() == "Perfect clear"
    assert screen.board_editor.board() is not None
    assert screen.save_button.isEnabled()


def test_review_save_updates_database_and_appends_corrections(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = ReviewScreen(seeded_context)
    qtbot.addWidget(screen)
    screen.show()
    alice_id = _game_id_for(seeded_context, "alice")
    board = screen.board_editor.board()
    assert board is not None
    post_loss = [cell for cell in board.cells if cell.state is CellState.POST_LOSS]
    reward_coord = post_loss[0].coord
    state_coord = post_loss[1].coord

    screen.bet_edit.setText("250.00")

    screen.board_editor.select(reward_coord)
    _select_combo(screen.reward_combo, RewardType.DIAMOND)
    screen.number_spin.setValue(3)

    screen.board_editor.select(state_coord)
    _select_combo(screen.state_combo, CellState.REVEALED)

    screen.save_current()

    with seeded_context.repository() as repository:
        stored = repository.get_game(alice_id)
        corrections = repository.list_corrections(alice_id)

    assert stored.bet == Decimal("250.00")
    assert stored.confidence == 1.0
    assert stored.provenance.reviewed_by_user is True
    assert stored.board.get_cell(reward_coord).reward is RewardType.DIAMOND
    assert stored.board.get_cell(reward_coord).adjacent_mines == 3
    assert stored.board.get_cell(state_coord).state is CellState.REVEALED

    fields = {correction.field for correction in corrections}
    assert "bet" in fields
    assert f"cell:{reward_coord.col},{reward_coord.row}:reward" in fields
    assert f"cell:{reward_coord.col},{reward_coord.row}:number" in fields
    assert f"cell:{state_coord.col},{state_coord.row}:state" in fields
    assert screen.queue_table.rowCount() == 0
    assert screen.detail_status.property("tone") == "success"
    assert "Saved." in screen.detail_status.text()
    screen.show_all_checkbox.setChecked(True)
    assert screen.queue_table.rowCount() == 2


def test_review_rejects_invalid_board_without_losing_edits(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = ReviewScreen(seeded_context)
    qtbot.addWidget(screen)
    alice_id = _game_id_for(seeded_context, "alice")
    board = screen.board_editor.board()
    assert board is not None
    bomb = next(cell for cell in board.cells if cell.state is CellState.BOMB)
    cells = list(board.cells)
    cells[bomb.coord.index] = Cell(
        coord=bomb.coord,
        state=CellState.REVEALED,
        adjacent_mines=0,
        reward=RewardType.MONEY_BAG,
    )
    invalid = Board(cells=tuple(cells))
    screen.board_editor.set_board(invalid)
    screen.bet_edit.setText("333.00")

    screen.save_current()

    assert screen.detail_status.property("tone") == "error"
    assert "8 or 9 mines" in screen.detail_status.text()
    assert screen.bet_edit.text() == "333.00"
    with seeded_context.repository() as repository:
        assert repository.get_game(alice_id).bet == Decimal("100.00")


def test_review_shows_frame_placeholder_without_source(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = ReviewScreen(seeded_context)
    qtbot.addWidget(screen)

    assert "No frame preview available" in screen.frame_preview.text()
    assert screen.frame_preview.source_pixmap is None or screen.frame_preview.pixmap().isNull()


def test_review_source_frame_card_is_tall_and_stretchable(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = ReviewScreen(seeded_context)
    qtbot.addWidget(screen)

    preview = screen.frame_preview
    assert preview.minimumHeight() >= 420
    assert preview.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Expanding
    assert preview.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Expanding


def test_review_renders_frame_from_injected_service(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    record = CropProfileRecord(
        id=1,
        name="sample",
        left_px=0,
        right_px=0,
        top_px=0,
        bottom_px=0,
        start_sec=0.0,
        end_sec=None,
        source_width=100,
        source_height=100,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    image = np.full((30, 40, 3), 120, dtype=np.uint8)
    service = GameFrameService(
        profile_loader=lambda _profile_id: record,
        frame_provider=lambda _config, _time: FrameSample(time_sec=1.0, image=image),
    )
    with seeded_context.repository() as repository:
        games = repository.list_games()
        game = games[0]
        repository.update_game(
            game.model_copy(
                update={
                    "provenance": game.provenance.model_copy(
                        update={
                            "source_path": "samples/x.mp4",
                            "frame_time_sec": 1.0,
                            "crop_profile_id": 1,
                        }
                    )
                }
            )
        )
    screen = ReviewScreen(seeded_context, frame_service=service)
    qtbot.addWidget(screen)
    screen.show()
    qtbot.wait(20)

    assert screen.frame_preview.source_pixmap is not None
    assert not screen.frame_preview.source_pixmap.isNull()
    assert "Source frame at 1.00 s" in screen.frame_status_label.text()


def test_review_empty_state_without_database(app_context: AppContext, qtbot: QtBot) -> None:
    screen = ReviewScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.queue_table.rowCount() == 0
    assert "No games yet" in screen.empty_label.text()
    assert not screen.save_button.isEnabled()


@pytest.mark.parametrize(("width", "height"), [(1220, 820), (1400, 900)])
def test_save_action_stays_visible_in_window(
    seeded_context: AppContext,
    qtbot: QtBot,
    qapp: QApplication,
    width: int,
    height: int,
) -> None:
    ThemeManager().apply(qapp, Theme.DARK)
    window = MainWindow(seeded_context)
    qtbot.addWidget(window)
    window.resize(width, height)
    window.show()
    window.navigate("review")
    qtbot.wait(50)

    screen = window.screens["review"]
    assert isinstance(screen, ReviewScreen)
    assert screen.queue_table.rowCount() >= 1
    screen.queue_table.selectRow(0)
    qtbot.wait(20)

    assert screen.save_button.isEnabled()
    assert screen.save_button.isVisibleTo(window)
    button_rect = QRect(
        screen.save_button.mapTo(window, QPoint(0, 0)),
        screen.save_button.size(),
    )
    assert window.rect().contains(button_rect), button_rect
    assert not screen.save_button.visibleRegion().isEmpty()

    ancestor = screen.save_button.parentWidget()
    while ancestor is not None and ancestor is not screen:
        assert not isinstance(ancestor, QScrollArea)
        ancestor = ancestor.parentWidget()


def test_review_threshold_uses_preferences_and_explicit_override(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    seeded_context.save_preferences(UserPreferences(review_threshold=0.99))

    from_preferences = ReviewScreen(seeded_context)
    qtbot.addWidget(from_preferences)
    explicit = ReviewScreen(seeded_context, threshold=0.5)
    qtbot.addWidget(explicit)

    assert from_preferences.queue_table.rowCount() == 2
    assert explicit.queue_table.rowCount() == 1
