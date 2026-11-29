from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from niko_sweeper.domain.board import Board, Cell, CellCoord
from niko_sweeper.domain.enums import CellState, GameOutcome, RewardType
from niko_sweeper.domain.game import Game, Provenance
from niko_sweeper.ingest.frames import FrameSample
from niko_sweeper.storage.repository import CropProfileRecord
from niko_sweeper.ui.game_services import (
    FieldCorrection,
    GameFrameService,
    apply_review,
    build_cell,
    corrections_for,
    derive_end_reason,
    export_games_jsonl,
    filter_games,
    review_candidates,
    review_queue,
    validate_review_board,
)

pytestmark = pytest.mark.ui

type BoardFactory = Callable[..., Board]
type GameFactory = Callable[..., Game]


def test_review_queue_keeps_low_confidence_lowest_first(game_factory: GameFactory) -> None:
    low = game_factory(confidence=0.20, created_at=datetime(2024, 1, 1, tzinfo=UTC))
    medium = game_factory(confidence=0.60, created_at=datetime(2024, 1, 2, tzinfo=UTC))
    high = game_factory(confidence=0.95)

    queued = review_queue([high, medium, low], 0.85)

    assert [game.id for game in queued] == [low.id, medium.id]
    assert review_candidates([high, medium, low], 0.85, show_all=True) == [low, medium, high]


def test_review_queue_excludes_human_reviewed_games(game_factory: GameFactory) -> None:
    reviewed = game_factory(
        confidence=0.2,
        provenance=Provenance(reviewed_by_user=True),
    )
    pending = game_factory(confidence=0.4)

    assert review_queue([reviewed, pending], 0.85) == [pending]
    assert review_candidates([reviewed, pending], 0.85, show_all=False) == [pending]
    assert review_candidates([reviewed, pending], 0.85, show_all=True) == [reviewed, pending]


def test_filter_games_applies_player_outcome_and_confidence(game_factory: GameFactory) -> None:
    alice_win = game_factory(
        player="Alice",
        confidence=0.9,
        outcome=GameOutcome.WIN,
        board=Board(
            cells=tuple(
                Cell(
                    coord=CellCoord(col=index % 4, row=index // 4),
                    state=CellState.REVEALED,
                    adjacent_mines=0,
                    reward=RewardType.MONEY_BAG,
                )
                for index in range(28)
            )
        ),
    )
    bob_loss = game_factory(player="bob", confidence=0.3, outcome=GameOutcome.LOSS)
    games = [alice_win, bob_loss]

    assert filter_games(games, player="ali") == [alice_win]
    assert filter_games(games, outcome=GameOutcome.LOSS) == [bob_loss]
    assert filter_games(games, min_confidence=0.5) == [alice_win]


def test_export_games_jsonl_writes_one_line_per_game(
    game_factory: GameFactory,
    tmp_path: Path,
) -> None:
    games = [game_factory(player="alice"), game_factory(player="bob")]
    path = tmp_path / "nested" / "deeper" / "games.jsonl"

    count = export_games_jsonl(games, path)

    assert path.parent.is_dir()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert count == len(games) == len(lines)
    assert '"player":"alice"' in lines[0]
    assert all(line.startswith("{") and line.endswith("}") for line in lines)


def test_build_cell_normalizes_hidden_and_requires_reward() -> None:
    coord = CellCoord(col=1, row=2)
    hidden = build_cell(coord, CellState.HIDDEN, RewardType.DIAMOND, 3)
    assert hidden.reward is None
    assert hidden.adjacent_mines is None

    bomb = build_cell(coord, CellState.BOMB, RewardType.MONEY_BAG, 4)
    assert bomb.reward is None
    assert bomb.adjacent_mines is None

    with pytest.raises(ValueError, match="need a reward"):
        build_cell(coord, CellState.REVEALED, None, 0)

    revealed = build_cell(coord, CellState.REVEALED, RewardType.DIAMOND, 2)
    assert revealed.reward is RewardType.DIAMOND
    assert revealed.adjacent_mines == 2
    assert revealed.confidence == 1.0


def test_apply_review_preserves_identity_and_marks_reviewed(
    game_factory: GameFactory,
    board_factory: BoardFactory,
) -> None:
    original = game_factory(
        provenance=Provenance(
            source_path="samples/x.mp4",
            frame_time_sec=1.5,
            ocr_confidence=0.72,
        )
    )
    edited_board = board_factory(bombs=8, revealed=6)

    edited = apply_review(
        original,
        player="carol",
        bet=Decimal("250"),
        payout=Decimal("0"),
        outcome=GameOutcome.LOSS,
        notes="fixed",
        board=edited_board,
    )

    assert edited.id == original.id
    assert edited.created_at == original.created_at
    assert edited.provenance.reviewed_by_user is True
    assert edited.provenance.source_path == "samples/x.mp4"
    assert edited.provenance.ocr_confidence == 0.72
    assert edited.confidence == 1.0
    assert edited.mine_count == 8
    assert edited.player == "carol"
    assert edited.bet == Decimal("250")


def test_apply_review_rejects_wrong_mine_count(
    game_factory: GameFactory,
    board_factory: BoardFactory,
) -> None:
    original = game_factory()
    with pytest.raises(ValueError, match="8 or 9 mines"):
        apply_review(
            original,
            player=original.player,
            bet=original.bet,
            payout=original.payout,
            outcome=GameOutcome.LOSS,
            notes=original.notes,
            board=board_factory(bombs=7),
        )


def test_validate_review_board_rejects_hidden_cells(
    board_factory: BoardFactory,
) -> None:
    board = board_factory(bombs=8)
    cells = list(board.cells)
    cells[20] = Cell(coord=cells[20].coord, state=CellState.HIDDEN)
    incomplete = Board(cells=tuple(cells))

    with pytest.raises(ValueError, match="incomplete"):
        validate_review_board(incomplete, GameOutcome.LOSS)


def test_corrections_for_reports_fields_and_cells(
    game_factory: GameFactory,
    board_factory: BoardFactory,
) -> None:
    original = game_factory(board=board_factory(bombs=8, revealed=5))
    board = original.board
    cells = list(board.cells)
    target = next(cell for cell in cells if cell.state is CellState.POST_LOSS)
    cells[target.coord.index] = Cell(
        coord=target.coord,
        state=CellState.REVEALED,
        adjacent_mines=2,
        reward=RewardType.DIAMOND,
    )
    edited = apply_review(
        original,
        player=original.player,
        bet=Decimal("200"),
        payout=original.payout,
        outcome=original.outcome,
        notes=original.notes,
        board=Board(cells=tuple(cells)),
    )

    corrections = corrections_for(original, edited)
    fields = {correction.field for correction in corrections}
    prefix = f"cell:{target.coord.col},{target.coord.row}"

    assert FieldCorrection("bet", "100.00", "200") in corrections
    assert f"{prefix}:state" in fields
    assert f"{prefix}:reward" in fields
    assert f"{prefix}:number" in fields


def test_derive_end_reason_distinguishes_win_styles(board_factory: BoardFactory) -> None:
    assert derive_end_reason(board_factory(bombs=8), GameOutcome.LOSS) == "Bomb"
    assert derive_end_reason(board_factory(bombs=8, revealed=20), GameOutcome.WIN) == (
        "Perfect clear"
    )
    assert derive_end_reason(board_factory(bombs=8, revealed=4), GameOutcome.WIN) == "Cash-out"
    assert derive_end_reason(board_factory(bombs=8), GameOutcome.UNKNOWN) == "Unknown"


def test_game_frame_service_returns_frame_with_injected_collaborators(
    game_factory: GameFactory,
) -> None:
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    sample = FrameSample(time_sec=3.0, image=image)
    record = CropProfileRecord(
        id=1,
        name="sample",
        left_px=10,
        right_px=20,
        top_px=0,
        bottom_px=0,
        start_sec=0.0,
        end_sec=None,
        source_width=100,
        source_height=100,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    service = GameFrameService(
        profile_loader=lambda profile_id: record if profile_id == 1 else None,
        frame_provider=lambda _config, _time: sample,
    )
    game = game_factory(
        provenance=Provenance(
            source_path="samples/x.mp4",
            frame_time_sec=3.0,
            crop_profile_id=1,
        )
    )

    lookup = service.load(game)

    assert lookup.available
    assert lookup.frame is sample
    assert lookup.warnings == ()


def test_game_frame_service_explains_missing_provenance(game_factory: GameFactory) -> None:
    service = GameFrameService(profile_loader=lambda _profile_id: None)
    game = game_factory(provenance=Provenance())

    lookup = service.load(game)

    assert not lookup.available
    assert any("source video" in warning for warning in lookup.warnings)
    assert any("frame time" in warning for warning in lookup.warnings)
    assert any("crop profile" in warning for warning in lookup.warnings)


def test_game_frame_service_reports_missing_profile(game_factory: GameFactory) -> None:
    service = GameFrameService(
        profile_loader=lambda _profile_id: None,
        frame_provider=lambda _config, _time: None,
    )
    game = game_factory(
        provenance=Provenance(source_path="samples/x.mp4", frame_time_sec=1.0, crop_profile_id=9)
    )

    lookup = service.load(game)

    assert not lookup.available
    assert lookup.warnings == ("Crop profile #9 is missing from the database.",)


def test_game_frame_service_reports_missing_frame(game_factory: GameFactory) -> None:
    record = CropProfileRecord(
        id=2,
        name="sample",
        left_px=0,
        right_px=0,
        top_px=0,
        bottom_px=0,
        start_sec=0.0,
        end_sec=None,
        source_width=None,
        source_height=None,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    service = GameFrameService(
        profile_loader=lambda _profile_id: record,
        frame_provider=lambda _config, _time: None,
    )
    game = game_factory(
        provenance=Provenance(source_path="samples/x.mp4", frame_time_sec=2.0, crop_profile_id=2)
    )

    lookup = service.load(game)

    assert not lookup.available
    assert "No frame at 2.00 s" in lookup.warnings[0]


def test_review_queue_is_deterministic_for_equal_confidence(game_factory: GameFactory) -> None:
    first = game_factory(confidence=0.5, created_at=datetime(2024, 1, 1, tzinfo=UTC))
    second = game_factory(id=uuid4(), confidence=0.5, created_at=datetime(2024, 1, 2, tzinfo=UTC))

    assert review_queue([second, first]) == [first, second]
