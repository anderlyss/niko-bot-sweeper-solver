from pathlib import Path
from uuid import UUID

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.main_window import MainWindow
from niko_sweeper.ui.screens.verify import VerifyScreen
from niko_sweeper.ui.theme import Theme, ThemeManager

pytestmark = pytest.mark.ui


def _game_id_for(context: AppContext, player: str) -> UUID:
    with context.repository() as repository:
        game = next(game for game in repository.list_games() if game.player == player)
        return game.id


def test_construction_progress_and_default_filter(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = VerifyScreen(seeded_context)
    qtbot.addWidget(screen)

    assert screen.total_count == 2
    assert screen.verified_count == 0
    assert screen.only_unverified_checkbox.isChecked()
    assert [game.player for game in screen.visible_games] == ["alice", "bob"]
    assert screen.current_game is not None
    assert screen.current_game.player == "alice"
    assert screen.progress_label.text() == "0 / 2 verified"
    assert "No frame preview available" in screen.frame_preview.text()
    assert screen.previous_button.isEnabled()
    assert screen.next_button.isEnabled()
    assert screen.fix_button.isEnabled()
    assert screen.verify_button.isEnabled()


def test_next_previous_and_select_game(seeded_context: AppContext, qtbot: QtBot) -> None:
    screen = VerifyScreen(seeded_context)
    qtbot.addWidget(screen)
    alice_id = _game_id_for(seeded_context, "alice")

    screen.next_game()
    assert screen.current_game is not None
    assert screen.current_game.player == "bob"

    screen.next_game()
    assert screen.current_game is not None
    assert screen.current_game.player == "alice"

    screen.previous_game()
    assert screen.current_game is not None
    assert screen.current_game.player == "bob"

    screen.select_game(alice_id)
    assert screen.current_game is not None
    assert screen.current_game.id == alice_id


def test_verify_current_marks_reviewed_and_advances(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = VerifyScreen(seeded_context)
    qtbot.addWidget(screen)
    alice_id = _game_id_for(seeded_context, "alice")
    bob_id = _game_id_for(seeded_context, "bob")

    screen.verify_current()

    with seeded_context.repository() as repository:
        alice = repository.get_game(alice_id)
        corrections = repository.list_corrections(alice_id)
    assert alice.provenance.reviewed_by_user is True
    assert corrections == []
    assert screen.verified_count == 1
    assert screen.progress_label.text() == "1 / 2 verified"
    assert screen.current_game is not None
    assert screen.current_game.id == bob_id
    assert [game.id for game in screen.visible_games] == [bob_id]

    screen.verify_current()

    with seeded_context.repository() as repository:
        bob = repository.get_game(bob_id)
        assert repository.list_corrections(bob_id) == []
    assert bob.provenance.reviewed_by_user is True
    assert screen.verified_count == 2
    assert screen.progress_label.text() == "2 / 2 verified"
    assert screen.visible_games == []
    assert screen.current_game is None
    assert "All boards verified" in screen.empty_label.text()
    assert not screen.verify_button.isEnabled()
    assert not screen.fix_button.isEnabled()


def test_request_fix_emits_uuid_without_mutating(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = VerifyScreen(seeded_context)
    qtbot.addWidget(screen)
    received: list[object] = []
    screen.reviewRequested.connect(received.append)
    alice_id = _game_id_for(seeded_context, "alice")
    with seeded_context.repository() as repository:
        before = repository.get_game(alice_id)

    screen.request_fix()

    assert received == [alice_id]
    assert isinstance(received[0], UUID)
    with seeded_context.repository() as repository:
        after = repository.get_game(alice_id)
    assert after == before
    assert after.provenance.reviewed_by_user is False


def test_show_all_filter_keeps_verified_boards(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = VerifyScreen(seeded_context)
    qtbot.addWidget(screen)
    screen.only_unverified_checkbox.setChecked(False)

    assert [game.player for game in screen.visible_games] == ["alice", "bob"]

    screen.verify_current()

    assert screen.verified_count == 1
    assert [game.player for game in screen.visible_games] == ["alice", "bob"]
    assert screen.current_game is not None
    assert screen.current_game.player == "bob"

    screen.verify_current()

    assert screen.verified_count == 2
    assert [game.player for game in screen.visible_games] == ["alice", "bob"]
    assert "All boards verified" not in screen.empty_label.text()


def test_empty_state_without_games(app_context: AppContext, qtbot: QtBot) -> None:
    screen = VerifyScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.total_count == 0
    assert screen.verified_count == 0
    assert screen.visible_games == []
    assert screen.current_game is None
    assert "Import a recording first" in screen.empty_label.text()
    assert not screen.verify_button.isEnabled()
    assert not screen.next_button.isEnabled()
    assert not screen.previous_button.isEnabled()
    assert not screen.fix_button.isEnabled()


def test_verify_screenshot(
    seeded_context: AppContext,
    qtbot: QtBot,
    qapp: QApplication,
) -> None:
    ThemeManager().apply(qapp, Theme.DARK)
    window = MainWindow(seeded_context)
    qtbot.addWidget(window)
    window.resize(1280, 820)
    window.show()
    window.navigate("verify")
    qtbot.wait(50)

    target = Path("/tmp/opencode/verify.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    assert window.grab().save(str(target))
    assert target.exists()
