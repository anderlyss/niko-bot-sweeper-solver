from decimal import Decimal

import pytest
from pydantic import ValidationError

from niko_sweeper.analytics.features import (
    FeatureDataset,
    GameEndReason,
    GameFeatures,
    all_safe_diamond_probability,
    all_safe_reward_counts,
)
from niko_sweeper.domain.board import CELL_COUNT, Board, Cell, all_coords
from niko_sweeper.domain.enums import (
    CellState,
    GameOutcome,
    PayoutKind,
    RewardType,
)
from niko_sweeper.domain.game import Game


def build_board(
    *,
    bombs: int = 0,
    revealed_bags: int = 0,
    revealed_diamonds: int = 0,
    post_loss_bags: int = 0,
    post_loss_diamonds: int = 0,
) -> Board:
    coords = list(all_coords())
    cells: list[Cell] = []
    index = 0

    for _ in range(bombs):
        cells.append(Cell(coord=coords[index], state=CellState.BOMB))
        index += 1
    for reward, count in (
        (RewardType.MONEY_BAG, revealed_bags),
        (RewardType.DIAMOND, revealed_diamonds),
    ):
        for _ in range(count):
            cells.append(
                Cell(
                    coord=coords[index],
                    state=CellState.REVEALED,
                    adjacent_mines=0,
                    reward=reward,
                )
            )
            index += 1
    for reward, count in (
        (RewardType.MONEY_BAG, post_loss_bags),
        (RewardType.DIAMOND, post_loss_diamonds),
    ):
        for _ in range(count):
            cells.append(
                Cell(
                    coord=coords[index],
                    state=CellState.POST_LOSS,
                    adjacent_mines=0,
                    reward=reward,
                )
            )
            index += 1
    while index < CELL_COUNT:
        cells.append(Cell(coord=coords[index], state=CellState.HIDDEN))
        index += 1
    return Board(cells=cells)


def make_game(**overrides: object) -> Game:
    values: dict[str, object] = {
        "bet": Decimal("100"),
        "board": build_board(bombs=8),
        "outcome": GameOutcome.LOSS,
    }
    values.update(overrides)
    return Game(**values)


def test_loss_counts_bombs_and_ignores_post_loss_rewards() -> None:
    board = build_board(
        bombs=8,
        revealed_bags=3,
        revealed_diamonds=2,
        post_loss_bags=4,
        post_loss_diamonds=6,
    )
    features = GameFeatures.from_game(
        make_game(board=board, outcome=GameOutcome.LOSS, mine_count=8)
    )

    assert features.opened_safe == 5
    assert features.post_loss_safe == 10
    assert features.bombs == 8
    assert features.bags == 3
    assert features.diamonds == 2
    assert features.mine_count == 8
    assert features.end_reason is GameEndReason.BOMB
    assert features.perfect_clear is False
    assert features.payout_known is False


def test_cash_out_win_with_hidden_cells() -> None:
    board = build_board(revealed_bags=6, revealed_diamonds=4)
    game = make_game(
        board=board,
        outcome=GameOutcome.WIN,
        mine_count=8,
        payout=Decimal("123.45"),
        payout_kind=PayoutKind.GROSS,
    )
    features = GameFeatures.from_game(game)

    assert features.opened_safe == 10
    assert features.mine_count == 8
    assert features.perfect_clear is False
    assert features.end_reason is GameEndReason.CASH_OUT
    assert features.net == Decimal("23.45")
    assert features.payout_known is True


def test_perfect_clear_win() -> None:
    board = build_board(bombs=8, revealed_bags=12, revealed_diamonds=8)
    game = make_game(
        board=board,
        outcome=GameOutcome.WIN,
        payout=Decimal("200"),
        payout_kind=PayoutKind.GROSS,
    )
    features = GameFeatures.from_game(game)

    assert features.mine_count == 8
    assert features.opened_safe == 20
    assert features.perfect_clear is True
    assert features.end_reason is GameEndReason.PERFECT_CLEAR


def test_unknown_payout_is_not_zero_and_can_be_filtered() -> None:
    unknown_board = build_board(revealed_bags=10)
    unknown = GameFeatures.from_game(
        make_game(board=unknown_board, outcome=GameOutcome.WIN, mine_count=8)
    )
    known = GameFeatures.from_game(
        make_game(
            board=unknown_board,
            outcome=GameOutcome.WIN,
            mine_count=8,
            payout=Decimal("150"),
            payout_kind=PayoutKind.GROSS,
        )
    )
    dataset = FeatureDataset(games=(unknown, known))

    assert unknown.payout is None
    assert unknown.net is None
    assert unknown.payout_known is False
    assert len(dataset.with_known_payout().games) == 1
    assert dataset.with_known_payout().games[0] is known


def test_unknown_outcome_has_unknown_end_reason() -> None:
    features = GameFeatures.from_game(
        make_game(
            board=build_board(),
            outcome=GameOutcome.UNKNOWN,
        )
    )

    assert features.end_reason is GameEndReason.UNKNOWN
    assert features.perfect_clear is False
    assert features.mine_count is None
    assert features.payout_known is False


def test_mine_count_from_complete_board() -> None:
    loss = GameFeatures.from_game(
        make_game(board=build_board(bombs=9, post_loss_bags=19), outcome=GameOutcome.LOSS)
    )
    win = GameFeatures.from_game(
        make_game(
            board=build_board(bombs=9, revealed_bags=19),
            outcome=GameOutcome.WIN,
        )
    )

    assert loss.mine_count == 9
    assert win.mine_count == 9


def test_dataset_dataframe_uses_float_but_keeps_decimal_features() -> None:
    game = make_game(
        board=build_board(revealed_bags=3),
        outcome=GameOutcome.WIN,
        mine_count=8,
        payout=Decimal("120.50"),
        payout_kind=PayoutKind.GROSS,
    )
    dataset = FeatureDataset.from_games([game])
    frame = dataset.to_dataframe()

    assert isinstance(dataset.games[0].bet, Decimal)
    assert isinstance(dataset.games[0].payout, Decimal)
    assert frame.loc[0, "bet"] == 100.0
    assert frame.loc[0, "payout"] == 120.5
    assert frame.loc[0, "payout_known"]
    assert dataset.end_reason_counts[GameEndReason.CASH_OUT] == 1


def test_bet_bucket_counts_uses_explicit_edges() -> None:
    low = make_game(bet=Decimal("100"))
    high = make_game(bet=Decimal("5000"))
    dataset = FeatureDataset.from_games([low, high])

    counts = dataset.bet_bucket_counts([0, 1000, 30000])

    assert counts["(0, 1000]"] == 1
    assert counts["(1000, 30000]"] == 1


def test_game_features_reject_float_money() -> None:
    game = make_game()
    feature = GameFeatures.from_game(game)
    with pytest.raises(ValueError, match="never a float"):
        GameFeatures.model_validate({**feature.model_dump(), "bet": 100.0})


def test_game_features_requires_bags_and_diamonds_to_match_opened_safe() -> None:
    valid = GameFeatures.from_game(
        make_game(
            board=build_board(revealed_bags=3, revealed_diamonds=2),
            outcome=GameOutcome.WIN,
            mine_count=8,
        )
    )
    payload = valid.model_dump()
    payload["opened_safe"] = valid.bags + valid.diamonds + 1

    with pytest.raises(ValidationError, match=r"bags \+ diamonds"):
        GameFeatures.model_validate(payload)


def _valid_cash_out_payload() -> dict[str, object]:
    valid = GameFeatures.from_game(
        make_game(
            board=build_board(revealed_bags=3, revealed_diamonds=2),
            outcome=GameOutcome.WIN,
            mine_count=8,
        )
    )
    return valid.model_dump()


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"end_reason": GameEndReason.BOMB, "outcome": GameOutcome.WIN},
            "bomb requires outcome loss",
        ),
        (
            {
                "end_reason": GameEndReason.PERFECT_CLEAR,
                "outcome": GameOutcome.WIN,
                "perfect_clear": False,
            },
            "perfect_clear requires outcome win and perfect_clear True",
        ),
        (
            {
                "end_reason": GameEndReason.CASH_OUT,
                "outcome": GameOutcome.WIN,
                "perfect_clear": True,
            },
            "cash_out requires outcome win and perfect_clear False",
        ),
        (
            {"end_reason": GameEndReason.UNKNOWN, "outcome": GameOutcome.WIN},
            "unknown requires outcome unknown",
        ),
    ],
)
def test_game_features_reject_impossible_end_reason_combinations(
    updates: dict[str, object],
    message: str,
) -> None:
    payload = _valid_cash_out_payload()
    payload.update(updates)

    with pytest.raises(ValidationError, match=message):
        GameFeatures.model_validate(payload)


def test_game_features_reject_perfect_clear_with_non_full_board() -> None:
    payload = _valid_cash_out_payload()
    payload.update(
        {
            "end_reason": GameEndReason.PERFECT_CLEAR,
            "outcome": GameOutcome.WIN,
            "perfect_clear": True,
            "mine_count": 8,
            "opened_safe": 5,
        }
    )

    with pytest.raises(ValidationError, match="opened_safe == CELL_COUNT - mine_count"):
        GameFeatures.model_validate(payload)


def test_win_without_derivable_mine_count_stays_unknown() -> None:
    feature = GameFeatures.from_game(
        make_game(
            board=build_board(revealed_bags=3, revealed_diamonds=2),
            outcome=GameOutcome.WIN,
        )
    )

    assert feature.mine_count is None
    assert feature.perfect_clear is False
    assert feature.end_reason is GameEndReason.CASH_OUT


def test_loss_still_derives_mine_count_from_bombs() -> None:
    feature = GameFeatures.from_game(
        make_game(board=build_board(bombs=8, post_loss_bags=20), outcome=GameOutcome.LOSS)
    )

    assert feature.mine_count == 8


@pytest.mark.parametrize("mine_count", [7, 10])
def test_game_features_reject_invalid_mine_count(mine_count: int) -> None:
    payload = _valid_cash_out_payload()
    payload["mine_count"] = mine_count

    with pytest.raises(ValidationError, match="8, 9, or None"):
        GameFeatures.model_validate(payload)


def test_all_safe_reward_counts_includes_post_loss_cells() -> None:
    board = build_board(
        bombs=8,
        revealed_bags=3,
        revealed_diamonds=2,
        post_loss_bags=4,
        post_loss_diamonds=6,
    )
    game = make_game(board=board, outcome=GameOutcome.LOSS, mine_count=8)

    assert all_safe_reward_counts([game]) == (8, 15)
    assert all_safe_diamond_probability([game]) == pytest.approx(8 / 15)


def test_all_safe_diamond_probability_is_none_without_safe_cells() -> None:
    game = make_game(board=build_board())

    assert all_safe_reward_counts([game]) == (0, 0)
    assert all_safe_diamond_probability([game]) is None
