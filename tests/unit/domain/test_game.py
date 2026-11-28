import json
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from uuid import UUID

import pytest
from pydantic import ValidationError

from niko_sweeper.domain.board import Board, Cell, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind, RewardType
from niko_sweeper.domain.game import (
    MAX_BET,
    MIN_BET,
    Game,
    PayoutObservation,
    Provenance,
)


def board_with_bombs(bomb_count: int) -> Board:
    bombs = set(all_coords()[:bomb_count])
    cells = [
        Cell(coord=coord, state=CellState.BOMB)
        if coord in bombs
        else Cell(
            coord=coord,
            state=CellState.POST_LOSS,
            adjacent_mines=0,
            reward=RewardType.MONEY_BAG,
        )
        for coord in all_coords()
    ]
    return Board(cells=cells)


def board_with_safe_cells(revealed: int, post_loss: int = 0) -> Board:
    coords = all_coords()
    visible = set(coords[: revealed + post_loss])
    revealed_coords = set(coords[:revealed])
    cells = []
    for coord in coords:
        if coord in revealed_coords:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=0,
                    reward=RewardType.MONEY_BAG,
                )
            )
        elif coord in visible:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.POST_LOSS,
                    adjacent_mines=0,
                    reward=RewardType.DIAMOND,
                )
            )
        else:
            cells.append(Cell(coord=coord, state=CellState.HIDDEN))
    return Board(cells=cells)


def make_game(**overrides: object) -> Game:
    values: dict[str, object] = {
        "bet": Decimal("100.00"),
        "board": board_with_bombs(8),
        "outcome": GameOutcome.LOSS,
        "payout_raw": "bet 100 won 120",
    }
    values.update(overrides)
    return Game(**values)


def test_defaults_are_uuid4_and_utc() -> None:
    game = make_game()
    assert isinstance(game.id, UUID)
    assert game.id.version == 4
    assert game.created_at.tzinfo is UTC
    assert game.mine_count == 8


@pytest.mark.parametrize(("bombs", "expected"), [(8, 8), (9, 9), (7, None), (10, None)])
def test_loss_mine_count_from_bombs(bombs: int, expected: int | None) -> None:
    game = make_game(board=board_with_bombs(bombs), outcome=GameOutcome.LOSS)
    assert game.mine_count == expected


@pytest.mark.parametrize(
    ("revealed", "post_loss", "expected"),
    [
        (20, 0, 8),
        (19, 0, 9),
        (12, 8, 8),
        (17, 0, None),
        (28, 0, None),
    ],
)
def test_win_mine_count_from_visible_safe_cells(
    revealed: int,
    post_loss: int,
    expected: int | None,
) -> None:
    game = make_game(
        board=board_with_safe_cells(revealed, post_loss),
        outcome=GameOutcome.WIN,
    )
    assert game.mine_count == expected


def test_unknown_outcome_does_not_derive_mine_count() -> None:
    game = make_game(outcome=GameOutcome.UNKNOWN)
    assert game.mine_count is None


def test_explicit_mine_count_is_validated_and_preserved() -> None:
    assert make_game(board=board_with_bombs(8), mine_count=8).mine_count == 8
    assert make_game(board=board_with_bombs(9), mine_count=9).mine_count == 9
    with pytest.raises(ValidationError, match="8 or 9"):
        make_game(mine_count=10)
    with pytest.raises(ValidationError, match="8 or 9"):
        make_game(mine_count=0)


def test_explicit_mine_count_contradicting_board_is_rejected() -> None:
    with pytest.raises(ValidationError, match="contradicts"):
        make_game(board=board_with_bombs(8), mine_count=9)
    with pytest.raises(ValidationError, match="contradicts"):
        make_game(board=board_with_bombs(9), mine_count=8)


@pytest.mark.parametrize(
    ("payout_kind", "payout", "expected"),
    [
        (PayoutKind.GROSS, Decimal("115.00"), Decimal("15.00")),
        (PayoutKind.NET, Decimal("15.00"), Decimal("15.00")),
        (PayoutKind.UNKNOWN, Decimal("15.00"), None),
        (PayoutKind.GROSS, None, None),
    ],
)
def test_net_derivation(
    payout_kind: PayoutKind,
    payout: Decimal | None,
    expected: Decimal | None,
) -> None:
    game = make_game(payout=payout, payout_kind=payout_kind)
    assert game.net == expected


def test_money_serializes_as_decimal_strings() -> None:
    game = make_game(
        bet=Decimal("100.1") + Decimal("0.2"),
        payout=Decimal("12.50"),
        payout_kind=PayoutKind.GROSS,
    )
    data = json.loads(game.model_dump_json())

    assert data["bet"] == "100.3"
    assert isinstance(data["bet"], str)
    assert data["payout"] == "12.50"
    assert isinstance(data["payout"], str)

    restored = Game.model_validate_json(game.model_dump_json())
    assert restored.bet == Decimal("100.3")
    assert str(restored.bet) == "100.3"
    assert restored.payout == Decimal("12.50")
    assert str(restored.payout) == "12.50"


def test_money_uses_plain_decimal_notation() -> None:
    game = make_game(bet=Decimal("1E+3"), payout=Decimal("100.30"))
    data = json.loads(game.model_dump_json())

    assert data["bet"] == "1000"
    assert data["payout"] == "100.30"
    assert isinstance(data["bet"], str)
    assert isinstance(data["payout"], str)

    restored = Game.model_validate_json(game.model_dump_json())
    assert str(restored.bet) == "1000"
    assert str(restored.payout) == "100.30"


def test_money_accepts_decimal_strings_and_rejects_floats() -> None:
    game = make_game(bet="100.2300")
    assert str(game.bet) == "100.2300"
    with pytest.raises(ValidationError, match="never a float"):
        make_game(bet=0.1)
    with pytest.raises(ValidationError, match="never a float"):
        make_game(payout=0.1)


def test_bet_boundaries_are_inclusive() -> None:
    assert make_game(bet=MIN_BET).bet == MIN_BET
    assert make_game(bet=MAX_BET).bet == MAX_BET
    for value in (Decimal("99.99"), Decimal("30000.01")):
        with pytest.raises(ValidationError, match="between"):
            make_game(bet=value)


@pytest.mark.parametrize(
    "value",
    [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_bet_rejects_non_finite_values(value: Decimal) -> None:
    with pytest.raises(ValidationError, match="finite"):
        make_game(bet=value)


@pytest.mark.parametrize("value", [Decimal("-0.01"), Decimal("-100")])
def test_payout_rejects_negative_values(value: Decimal) -> None:
    with pytest.raises(ValidationError, match="non-negative"):
        make_game(payout=value)


@pytest.mark.parametrize(
    "value",
    [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_payout_rejects_non_finite_values(value: Decimal) -> None:
    with pytest.raises(ValidationError, match="finite"):
        make_game(payout=value)


def test_payout_observation_is_permissive_but_finite_and_non_negative() -> None:
    observation = PayoutObservation(
        raw_text="raw",
        bet=Decimal("1.2300"),
        payout=Decimal("4.50"),
    )
    assert observation.bet == Decimal("1.2300")

    with pytest.raises(ValidationError, match="non-negative"):
        PayoutObservation(raw_text="raw", bet=Decimal("-1"))
    with pytest.raises(ValidationError, match="non-negative"):
        PayoutObservation(raw_text="raw", payout=Decimal("-1"))
    with pytest.raises(ValidationError, match="finite"):
        PayoutObservation(raw_text="raw", payout=Decimal("Infinity"))


def test_created_at_rejects_naive_and_normalizes_to_utc() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        make_game(created_at=datetime(2024, 1, 1, 12, 0))

    source = datetime(2024, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=3)))
    game = make_game(created_at=source)
    assert game.created_at == datetime(2024, 1, 1, 9, 0, tzinfo=UTC)
    assert game.created_at.tzinfo is UTC


def test_game_is_frozen() -> None:
    game = make_game()
    with pytest.raises(ValidationError):
        game.notes = "edited"  # type: ignore[misc]


def test_payout_observation_serializes_money_as_strings() -> None:
    observation = PayoutObservation(
        raw_text="bet 1.2300 won 4.50",
        bet=Decimal("1.2300"),
        payout=Decimal("4.50"),
        currency="coins",
        confidence=0.8,
    )
    data = json.loads(observation.model_dump_json())
    assert data["bet"] == "1.2300"
    assert data["payout"] == "4.50"
    assert data["currency"] == "coins"


def test_provenance_defaults_are_empty() -> None:
    provenance = Provenance()
    assert provenance.source_path is None
    assert provenance.reviewed_by_user is False
    assert provenance.ocr_confidence is None


def test_payout_raw_is_kept_on_the_game() -> None:
    game = make_game(payout_raw="bet 100.00 won 120.50")
    assert game.payout_raw == "bet 100.00 won 120.50"
    assert json.loads(game.model_dump_json())["payout_raw"] == "bet 100.00 won 120.50"
