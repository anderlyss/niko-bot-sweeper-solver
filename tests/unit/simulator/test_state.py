import random
from decimal import Decimal

import pytest

from niko_sweeper.domain.board import CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.simulator import (
    EndReason,
    FirstClickMode,
    GeneratedRound,
    GeneratorConfig,
    GeneratorHypothesis,
    RewardPayoutConfig,
    RoundState,
    generate_round,
)

BET = Decimal("100")
REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("10"),
    bag_bet_fraction=Decimal("0"),
    diamond_multiplier=Decimal("1.2"),
    diamond_probability=0.0,
    perfect_clear_bonus_fixed=Decimal("100"),
    perfect_clear_bonus_bet_fraction=Decimal("0"),
)

FLOOD_MINES = {
    CellCoord(col=2, row=0),
    CellCoord(col=0, row=2),
    CellCoord(col=0, row=5),
    CellCoord(col=1, row=5),
    CellCoord(col=2, row=5),
    CellCoord(col=3, row=5),
    CellCoord(col=0, row=6),
    CellCoord(col=1, row=6),
}
FLOOD_CLEAR = {
    CellCoord(col=0, row=0),
    CellCoord(col=1, row=0),
    CellCoord(col=0, row=1),
}
FLOOD_FIRST = CellCoord(col=0, row=0)


def _generated(
    mines: set[CellCoord],
    clear: set[CellCoord],
    first_click: CellCoord,
    rewards: dict[CellCoord, RewardType] | None = None,
) -> GeneratedRound:
    overrides = {} if rewards is None else rewards
    safe = set(all_coords()) - mines
    reward_map = {
        coord: overrides.get(coord, RewardType.MONEY_BAG)
        for coord in sorted(safe, key=lambda c: c.index)
    }
    return GeneratedRound(
        mines=frozenset(mines),
        clear_cells=frozenset(clear),
        rewards=reward_map,
        mine_count=len(mines),
        first_click=first_click,
    )


def _flood_round() -> GeneratedRound:
    return _generated(
        FLOOD_MINES,
        FLOOD_CLEAR,
        FLOOD_FIRST,
        rewards={
            CellCoord(col=0, row=0): RewardType.MONEY_BAG,
            CellCoord(col=1, row=0): RewardType.DIAMOND,
            CellCoord(col=0, row=1): RewardType.MONEY_BAG,
        },
    )


PER_BET_REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("10"),
    bag_bet_fraction=Decimal("0"),
    diamond_multiplier=Decimal("1.2"),
    diamond_probability=0.0,
    perfect_clear_bonus_fixed=Decimal("0"),
    perfect_clear_bonus_bet_fraction=Decimal("0.5"),
    base_bet_fraction=Decimal("-0.25"),
    mine_count_9_bonus_bet_fraction=Decimal("0.1"),
)


def _nine_mine_round() -> GeneratedRound:
    return _generated(
        FLOOD_MINES | {CellCoord(col=3, row=0)},
        FLOOD_CLEAR,
        FLOOD_FIRST,
        rewards={
            CellCoord(col=0, row=0): RewardType.MONEY_BAG,
            CellCoord(col=1, row=0): RewardType.DIAMOND,
            CellCoord(col=0, row=1): RewardType.MONEY_BAG,
        },
    )


def test_flood_fill_opens_zero_region_and_numbered_border() -> None:
    state = RoundState(_flood_round(), REWARDS, BET, FirstClickMode.SINGLE)

    expected_opened = {
        CellCoord(col=0, row=0),
        CellCoord(col=1, row=0),
        CellCoord(col=0, row=1),
    }
    assert state.opened_cells == 3
    assert set(state.hidden_cells).isdisjoint(expected_opened)
    assert state.accumulated == Decimal("32")
    assert state.end_reason is None
    assert not state.is_over

    board = state.to_solver_board()
    revealed = {cell.coord: cell for cell in board.cells if cell.state is CellState.REVEALED}
    assert set(revealed) == expected_opened
    assert revealed[CellCoord(col=0, row=0)].adjacent_mines == 0
    assert revealed[CellCoord(col=1, row=0)].adjacent_mines == 1
    assert revealed[CellCoord(col=0, row=1)].adjacent_mines == 1
    assert all(cell.state is not CellState.BOMB for cell in board.cells)


def test_flood_fill_handles_a_connected_zero_region() -> None:
    mines = {
        CellCoord(col=2, row=0),
        CellCoord(col=2, row=1),
        CellCoord(col=0, row=3),
        CellCoord(col=0, row=5),
        CellCoord(col=0, row=6),
        CellCoord(col=1, row=6),
        CellCoord(col=2, row=6),
        CellCoord(col=3, row=6),
    }
    clear = {
        CellCoord(col=0, row=0),
        CellCoord(col=3, row=3),
        CellCoord(col=3, row=4),
    }
    generated = _generated(mines, clear, CellCoord(col=0, row=0))

    state = RoundState(generated, REWARDS, BET, FirstClickMode.SINGLE)

    zero_region = {CellCoord(col=0, row=0), CellCoord(col=0, row=1)}
    border = {
        CellCoord(col=1, row=0),
        CellCoord(col=1, row=1),
        CellCoord(col=0, row=2),
    }
    revealed = {
        cell.coord for cell in state.to_solver_board().cells if cell.state is CellState.REVEALED
    }
    assert revealed == zero_region | border
    assert state.opened_cells == 5
    assert state.accumulated == Decimal("50")


def test_bomb_ends_round_with_zero_payout_and_preserves_accumulated() -> None:
    state = RoundState(_flood_round(), REWARDS, BET, FirstClickMode.SINGLE)

    state.reveal(CellCoord(col=2, row=0))

    assert state.is_over
    assert state.end_reason is EndReason.BOMB
    assert state.perfect_clear is False
    assert state.accumulated == Decimal("32")
    assert state.payout == Decimal("0")
    assert state.net == -BET
    assert state.clicks == 2
    assert all(cell.state is not CellState.BOMB for cell in state.to_solver_board().cells)


def test_cash_out_pays_accumulated_only() -> None:
    state = RoundState(_flood_round(), REWARDS, BET, FirstClickMode.SINGLE)

    state.cash_out()

    assert state.is_over
    assert state.end_reason is EndReason.CASH_OUT
    assert state.accumulated == Decimal("32")
    assert state.payout == Decimal("32")
    assert state.net == state.accumulated - BET
    assert state.net == Decimal("-68")
    assert state.perfect_clear is False


def test_perfect_clear_pays_accumulated_plus_bonus() -> None:
    config = GeneratorConfig()
    generated = generate_round(
        config,
        CellCoord(col=0, row=0),
        random.Random(2026),
        diamond_probability=0.2,
    )
    state = RoundState(generated, REWARDS, BET, FirstClickMode.SINGLE)

    for coord in all_coords():
        if state.is_over:
            break
        if coord in generated.mines or coord not in state.hidden_cells:
            continue
        state.reveal(coord)

    expected_accumulated = sum(
        (
            REWARDS.reward_value(generated.rewards[coord], BET)
            for coord in set(all_coords()) - generated.mines
        ),
        Decimal(0),
    )
    expected_bonus = REWARDS.perfect_clear_bonus(BET)

    assert state.is_over
    assert state.end_reason is EndReason.PERFECT_CLEAR
    assert state.perfect_clear is True
    assert state.opened_cells == state.total_safe_cells
    assert state.accumulated == expected_accumulated
    assert state.payout == expected_accumulated + expected_bonus
    assert state.net == state.payout - BET


@pytest.mark.parametrize("hypothesis", list(GeneratorHypothesis))
def test_clear_set_mode_opens_three_safe_cells(hypothesis: GeneratorHypothesis) -> None:
    config = GeneratorConfig(
        hypothesis=hypothesis,
        first_click_mode=FirstClickMode.CLEAR_SET,
    )
    generated = generate_round(
        config,
        CellCoord(col=0, row=0),
        random.Random(7),
        diamond_probability=0.1,
    )

    state = RoundState(generated, REWARDS, BET, FirstClickMode.CLEAR_SET)
    revealed = {
        cell.coord for cell in state.to_solver_board().cells if cell.state is CellState.REVEALED
    }

    assert state.opened_cells >= 3
    assert generated.clear_cells <= revealed
    assert revealed.isdisjoint(generated.mines)


def test_reveal_after_end_raises() -> None:
    state = RoundState(_flood_round(), REWARDS, BET, FirstClickMode.SINGLE)
    state.cash_out()

    with pytest.raises(RuntimeError):
        state.reveal(CellCoord(col=0, row=0))


def test_bet_must_be_decimal_and_within_limits() -> None:
    generated = _flood_round()
    with pytest.raises(TypeError):
        RoundState(generated, REWARDS, 100.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RoundState(generated, REWARDS, Decimal("99"))
    with pytest.raises(ValueError):
        RoundState(generated, REWARDS, Decimal("30001"))


def test_cash_out_includes_base_and_nine_mine_bonus() -> None:
    state = RoundState(_nine_mine_round(), PER_BET_REWARDS, BET, FirstClickMode.SINGLE)

    assert state.generated.mine_count == 9
    assert state.accumulated == Decimal("32")
    expected = max(
        Decimal(0),
        PER_BET_REWARDS.base_value(BET)
        + PER_BET_REWARDS.mine_count_bonus(BET, 9)
        + state.accumulated,
    )
    assert expected == Decimal("17")
    assert state.cash_out_value == expected

    state.cash_out()

    assert state.end_reason is EndReason.CASH_OUT
    assert state.payout == expected
    assert state.net == expected - BET
    assert state.net == Decimal("-83")


def test_nine_mine_bonus_does_not_apply_to_eight_mine_rounds() -> None:
    state = RoundState(_flood_round(), PER_BET_REWARDS, BET, FirstClickMode.SINGLE)

    assert state.generated.mine_count == 8
    assert state.accumulated == Decimal("32")
    expected = max(
        Decimal(0),
        PER_BET_REWARDS.base_value(BET)
        + PER_BET_REWARDS.mine_count_bonus(BET, 8)
        + state.accumulated,
    )
    assert expected == Decimal("7")
    assert state.cash_out_value == expected


def test_cash_out_clamps_a_negative_base_to_zero() -> None:
    config = PER_BET_REWARDS.model_copy(update={"base_bet_fraction": Decimal("-1.5")})
    state = RoundState(_nine_mine_round(), config, BET, FirstClickMode.SINGLE)

    gross = config.base_value(BET) + config.mine_count_bonus(BET, 9) + state.accumulated
    assert gross < 0
    assert state.cash_out_value == Decimal(0)

    state.cash_out()

    assert state.payout == Decimal(0)
    assert state.net == -BET


def test_perfect_clear_adds_bonus_before_clamping() -> None:
    # The pre-bonus total is negative here, so clamping before the bonus would overpay by
    # exactly the size of that deficit.
    config = PER_BET_REWARDS.model_copy(update={"base_bet_fraction": Decimal("-2.05")})
    state = RoundState(_nine_mine_round(), config, BET, FirstClickMode.SINGLE)

    for coord in all_coords():
        if state.is_over:
            break
        if coord in state.generated.mines or coord not in state.hidden_cells:
            continue
        state.reveal(coord)

    assert state.end_reason is EndReason.PERFECT_CLEAR
    assert state.accumulated == Decimal("192")
    expected = max(
        Decimal(0),
        config.base_value(BET)
        + config.mine_count_bonus(BET, 9)
        + state.accumulated
        + config.perfect_clear_bonus(BET),
    )
    assert expected == Decimal("47")
    assert state.payout == expected
    assert state.net == expected - BET


def test_bomb_does_not_pay_base_or_nine_mine_bonus() -> None:
    state = RoundState(_nine_mine_round(), PER_BET_REWARDS, BET, FirstClickMode.SINGLE)

    state.reveal(CellCoord(col=2, row=0))

    assert state.end_reason is EndReason.BOMB
    assert state.accumulated == Decimal("32")
    assert state.payout == Decimal("0")
    assert state.net == -BET
