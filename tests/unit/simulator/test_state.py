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

BASE_MINES = {
    CellCoord(col=2, row=0),
    CellCoord(col=0, row=2),
    CellCoord(col=0, row=5),
    CellCoord(col=1, row=5),
    CellCoord(col=2, row=5),
    CellCoord(col=3, row=5),
    CellCoord(col=0, row=6),
    CellCoord(col=1, row=6),
}
CLEAR_CELLS = {
    CellCoord(col=0, row=0),
    CellCoord(col=1, row=0),
    CellCoord(col=0, row=1),
}
FIRST_CLICK = CellCoord(col=0, row=0)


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


def _base_round() -> GeneratedRound:
    return _generated(
        BASE_MINES,
        CLEAR_CELLS,
        FIRST_CLICK,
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
        BASE_MINES | {CellCoord(col=3, row=0)},
        CLEAR_CELLS,
        FIRST_CLICK,
        rewards={
            CellCoord(col=0, row=0): RewardType.MONEY_BAG,
            CellCoord(col=1, row=0): RewardType.DIAMOND,
            CellCoord(col=0, row=1): RewardType.MONEY_BAG,
        },
    )


def _revealed(state: RoundState) -> set[CellCoord]:
    return {
        cell.coord for cell in state.to_solver_board().cells if cell.state is CellState.REVEALED
    }


def test_single_first_click_opens_only_the_first_cell() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.SINGLE)

    assert state.opened_cells == 1
    assert _revealed(state) == {FIRST_CLICK}
    assert state.accumulated == Decimal("10")
    assert state.end_reason is None
    assert not state.is_over


def test_zero_does_not_open_neighbours_and_next_click_opens_one_cell() -> None:
    # FIRST_CLICK is a zero cell: neither orthogonal neighbour is a mine. Without flood fill
    # only that cell may open.
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.SINGLE)
    left_neighbour = CellCoord(col=0, row=1)
    right_neighbour = CellCoord(col=1, row=0)

    assert state.opened_cells == 1
    assert left_neighbour in state.hidden_cells
    assert right_neighbour in state.hidden_cells

    state.reveal(right_neighbour)

    assert state.opened_cells == 2
    assert state.accumulated == Decimal("22")
    assert left_neighbour in state.hidden_cells
    assert _revealed(state) == {FIRST_CLICK, right_neighbour}


def test_default_first_click_opens_exactly_the_clear_set_without_neighbours() -> None:
    state = RoundState(_base_round(), REWARDS, BET)

    assert _revealed(state) == CLEAR_CELLS
    assert state.opened_cells == 3
    assert state.accumulated == Decimal("32")
    assert CellCoord(col=1, row=1) in state.hidden_cells
    assert all(cell.state is not CellState.BOMB for cell in state.to_solver_board().cells)
    assert not state.is_over


def test_explicit_clear_set_matches_the_default() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)

    assert _revealed(state) == CLEAR_CELLS
    assert state.opened_cells == 3
    assert state.accumulated == Decimal("32")


def test_bomb_ends_round_with_zero_payout_and_preserves_accumulated() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)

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
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)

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
    state = RoundState(generated, REWARDS, BET)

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
def test_clear_set_mode_opens_exactly_three_safe_cells(hypothesis: GeneratorHypothesis) -> None:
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

    assert state.opened_cells == 3
    assert _revealed(state) == set(generated.clear_cells)
    assert _revealed(state).isdisjoint(generated.mines)


def test_reveal_after_end_raises() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)
    state.cash_out()

    with pytest.raises(RuntimeError):
        state.reveal(CellCoord(col=0, row=0))


def test_bet_must_be_decimal_and_within_limits() -> None:
    generated = _base_round()
    with pytest.raises(TypeError):
        RoundState(generated, REWARDS, 100.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RoundState(generated, REWARDS, Decimal("99"))
    with pytest.raises(ValueError):
        RoundState(generated, REWARDS, Decimal("30001"))


def test_cash_out_includes_base_and_nine_mine_bonus() -> None:
    state = RoundState(_nine_mine_round(), PER_BET_REWARDS, BET, FirstClickMode.CLEAR_SET)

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
    state = RoundState(_base_round(), PER_BET_REWARDS, BET, FirstClickMode.CLEAR_SET)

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
    state = RoundState(_nine_mine_round(), config, BET, FirstClickMode.CLEAR_SET)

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
    state = RoundState(_nine_mine_round(), config, BET, FirstClickMode.CLEAR_SET)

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
    state = RoundState(_nine_mine_round(), PER_BET_REWARDS, BET, FirstClickMode.CLEAR_SET)

    state.reveal(CellCoord(col=2, row=0))

    assert state.end_reason is EndReason.BOMB
    assert state.accumulated == Decimal("32")
    assert state.payout == Decimal("0")
    assert state.net == -BET


def _sampled_mines() -> frozenset[CellCoord]:
    # Swap one hidden mine for another hidden cell that is adjacent to the same opened number.
    return frozenset((set(BASE_MINES) - {CellCoord(col=3, row=5)}) | {CellCoord(col=2, row=6)})


def test_clone_with_world_preserves_progress_and_does_not_mutate_original() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)
    extra = CellCoord(col=3, row=6)
    state.reveal(extra)
    original_opened = state.opened_cells
    original_accumulated = state.accumulated
    original_clicks = state.clicks
    sampled_mines = _sampled_mines()

    clone = state.clone_with_world(sampled_mines, rng=random.Random(7))

    assert clone.generated.mines == sampled_mines
    assert clone.generated.mines != frozenset(BASE_MINES)
    assert state.generated.mines == frozenset(BASE_MINES)
    assert _revealed(clone) == _revealed(state)
    assert clone.opened_cells == original_opened
    assert clone.accumulated == original_accumulated
    assert clone.clicks == original_clicks
    assert clone.end_reason is None
    for coord in _revealed(state):
        assert clone.generated.rewards[coord] == state.generated.rewards[coord]

    safe_hidden = next(coord for coord in clone.hidden_cells if coord not in sampled_mines)
    clone.reveal(safe_hidden)

    assert clone.opened_cells == original_opened + 1
    assert state.opened_cells == original_opened
    assert state.accumulated == original_accumulated
    assert state.clicks == original_clicks


def test_clone_with_world_rejects_opened_cells_as_sampled_mines() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)
    opened = next(iter(_revealed(state)))

    with pytest.raises(ValueError, match="subset of the currently hidden"):
        state.clone_with_world(frozenset({opened}))


def test_clone_with_world_requires_exact_hidden_reward_coverage() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)
    sampled_mines = _sampled_mines()

    with pytest.raises(ValueError, match="hidden_rewards"):
        state.clone_with_world(sampled_mines, {})


def test_clone_with_world_rejects_mines_that_change_opened_numbers() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)
    # Adding (1, 1) next to the opened (1, 0)/(0, 1) changes their visible numbers.
    inconsistent = frozenset(
        (set(BASE_MINES) - {CellCoord(col=3, row=5)}) | {CellCoord(col=1, row=1)}
    )

    with pytest.raises(ValueError, match="opened numbers"):
        state.clone_with_world(inconsistent)


def test_clone_with_world_preserves_a_voluntary_end_state() -> None:
    state = RoundState(_base_round(), REWARDS, BET, FirstClickMode.CLEAR_SET)
    state.cash_out()

    clone = state.clone_with_world(_sampled_mines(), rng=random.Random(3))

    assert clone.is_over is True
    assert clone.end_reason is EndReason.CASH_OUT
    assert clone.payout == state.payout
    assert clone.clicks == state.clicks
    assert state.is_over is True
