import random
from decimal import Decimal
from typing import cast

import pytest

from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.simulator import (
    BayesianGreedy,
    CashOut,
    CashOutAt,
    CashOutAtValue,
    Click,
    CornerFirst,
    EVGreedy,
    EVGreedyCashOut,
    FirstClickMode,
    FixedFirstClick,
    GeneratedRound,
    NeverCashOut,
    RandomSafe,
    RewardPayoutConfig,
    RoundState,
    Strategy,
)
from niko_sweeper.solver import SolveRequest, solve

BET = Decimal("100")
REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("10"),
    bag_bet_fraction=Decimal("0.02"),
    diamond_multiplier=Decimal("1.18"),
    diamond_probability=0.1,
)
PRIOR = (0.5, 0.5)
CORNERS = {
    CellCoord(col=0, row=0),
    CellCoord(col=3, row=0),
    CellCoord(col=0, row=6),
    CellCoord(col=3, row=6),
}
FORCED_MINES = {CellCoord(col=1, row=0), CellCoord(col=0, row=1)}
OTHER_MINES = {
    CellCoord(col=0, row=5),
    CellCoord(col=1, row=5),
    CellCoord(col=2, row=5),
    CellCoord(col=3, row=5),
    CellCoord(col=0, row=6),
    CellCoord(col=1, row=6),
    CellCoord(col=2, row=6),
}


def _constrained_state() -> RoundState:
    mines = FORCED_MINES | OTHER_MINES
    safe = set(all_coords()) - mines
    generated = GeneratedRound(
        mines=frozenset(mines),
        clear_cells=frozenset(
            {CellCoord(col=0, row=0), CellCoord(col=2, row=2), CellCoord(col=3, row=3)}
        ),
        rewards=dict.fromkeys(sorted(safe, key=lambda c: c.index), RewardType.MONEY_BAG),
        mine_count=len(mines),
        first_click=CellCoord(col=0, row=0),
    )
    return RoundState(generated, REWARDS, BET, FirstClickMode.SINGLE)


def _neighbours(coord: CellCoord) -> tuple[CellCoord, ...]:
    result: list[CellCoord] = []
    for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < 4 and 0 <= row < 7:
            result.append(CellCoord(col=col, row=row))
    return tuple(result)


def _forced_hidden_mine_board() -> Board:
    known_bombs = {
        CellCoord(col=0, row=5),
        CellCoord(col=1, row=5),
        CellCoord(col=2, row=5),
        CellCoord(col=3, row=5),
        CellCoord(col=0, row=6),
        CellCoord(col=1, row=6),
    }
    all_mines = FORCED_MINES | known_bombs
    cells: list[Cell] = []
    for coord in all_coords():
        if coord in FORCED_MINES:
            cells.append(Cell(coord=coord, state=CellState.HIDDEN))
        elif coord in known_bombs:
            cells.append(Cell(coord=coord, state=CellState.BOMB))
        else:
            number = sum(neighbour in all_mines for neighbour in _neighbours(coord))
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=number,
                    reward=RewardType.MONEY_BAG,
                )
            )
    return Board(cells=tuple(cells))


class _StaticRoundState:
    """Minimal state double for cash-out policies that only need the solver board."""

    def __init__(
        self,
        board: Board,
        accumulated: Decimal,
        cash_out_value: Decimal | None = None,
    ) -> None:
        self._board = board
        self.reward_config = REWARDS
        self.bet = BET
        self.accumulated = accumulated
        self._cash_out_value = accumulated if cash_out_value is None else cash_out_value

    def to_solver_board(self) -> Board:
        return self._board

    @property
    def cash_out_value(self) -> Decimal:
        return max(Decimal(0), self._cash_out_value)


class _RecordingCashOut:
    def __init__(self) -> None:
        self.priors: list[tuple[float, float]] = []

    @property
    def name(self) -> str:
        return "recording_cash_out"

    def should_cash_out(
        self,
        _state: RoundState,
        mine_prior: tuple[float, float],
    ) -> bool:
        self.priors.append(mine_prior)
        return False


def test_corner_first_picks_a_corner() -> None:
    policy = CornerFirst()
    for seed in range(30):
        assert policy.choose_first_click(random.Random(seed)) in CORNERS


def test_fixed_first_click_returns_configured_cell() -> None:
    cell = CellCoord(col=2, row=3)
    policy = FixedFirstClick(cell)
    assert policy.choose_first_click(random.Random(0)) == cell


def test_bayesian_greedy_avoids_guaranteed_mine_when_safe_cell_exists() -> None:
    state = _constrained_state()
    # Revealing (1, 1) adds a second saturated constraint: its two mine neighbours stay
    # forced, while the rest of its neighbourhood becomes guaranteed safe.
    state.reveal(CellCoord(col=1, row=1))

    result = solve(SolveRequest(board=state.to_solver_board(), mine_prior=PRIOR))
    assert set(result.mine_cells) >= FORCED_MINES
    assert result.safe_cells

    chosen = BayesianGreedy().choose(state, PRIOR, random.Random(0))

    assert chosen in state.hidden_cells
    assert chosen in result.safe_cells
    assert chosen not in FORCED_MINES


def test_cash_out_at_triggers_on_opened_cells() -> None:
    state = _constrained_state()
    assert state.opened_cells == 1

    assert CashOutAt(1).should_cash_out(state, PRIOR) is True
    assert CashOutAt(2).should_cash_out(state, PRIOR) is False
    assert NeverCashOut().should_cash_out(state, PRIOR) is False


def test_choose_move_passes_strategy_prior_to_cash_out_policy() -> None:
    state = _constrained_state()
    recorder = _RecordingCashOut()
    strategy = Strategy(
        first_click=CornerFirst(),
        continuation=BayesianGreedy(),
        cash_out=recorder,
        mine_prior=(0.8, 0.2),
    )

    move = strategy.choose_move(state, random.Random(0))

    assert isinstance(move, Click)
    assert recorder.priors == [(0.8, 0.2)]


def test_ev_cash_out_continues_with_guaranteed_safe_hidden_cell() -> None:
    state = _constrained_state()
    state.reveal(CellCoord(col=1, row=1))
    result = solve(SolveRequest(board=state.to_solver_board(), mine_prior=PRIOR))

    assert result.best_click_survival == 1.0
    assert state.accumulated > 0
    assert EVGreedyCashOut().should_cash_out(state, PRIOR) is False


def test_ev_cash_out_stops_when_all_hidden_cells_are_forced_mines() -> None:
    board = _forced_hidden_mine_board()
    result = solve(SolveRequest(board=board, mine_count=8, mine_prior=PRIOR))

    assert result.best_click_survival == 0.0
    assert all(probability == 1.0 for probability in result.probabilities.values())

    fake_state = _StaticRoundState(board, Decimal("25"))
    policy = EVGreedyCashOut()

    assert policy.should_cash_out(cast(RoundState, fake_state), PRIOR) is True


def test_ev_cash_out_uses_base_and_mine_inclusive_value() -> None:
    board = _constrained_state().to_solver_board()
    result = solve(SolveRequest(board=board, mine_prior=PRIOR))
    assert result.best_click_survival is not None
    survival = Decimal(str(result.best_click_survival))
    assert Decimal(0) < survival < Decimal(1)

    mean_reward = REWARDS.to_reward_model(BET).mean_safe_reward
    break_even = survival * mean_reward / (Decimal(1) - survival)

    accumulated = break_even / Decimal(2)
    banked = break_even * Decimal(2)
    assert accumulated < survival * (accumulated + mean_reward)
    assert banked >= survival * (banked + mean_reward)

    policy = EVGreedyCashOut()
    accumulated_only = _StaticRoundState(board, accumulated)
    base_inclusive = _StaticRoundState(board, accumulated, banked)

    assert policy.should_cash_out(cast(RoundState, accumulated_only), PRIOR) is False
    assert policy.should_cash_out(cast(RoundState, base_inclusive), PRIOR) is True


def test_ev_greedy_picks_maximum_expected_reward() -> None:
    state = _constrained_state()
    model = REWARDS.to_reward_model(BET)
    result = solve(
        SolveRequest(
            board=state.to_solver_board(),
            mine_prior=PRIOR,
            reward_model=model,
        )
    )

    chosen = EVGreedy().choose(state, PRIOR, random.Random(0))

    assert chosen in state.hidden_cells
    assert result.expected_rewards[chosen] == max(result.expected_rewards.values())
    assert chosen not in FORCED_MINES


def test_random_safe_and_bayesian_are_deterministic_with_seed() -> None:
    state = _constrained_state()
    first_random = RandomSafe().choose(state, PRIOR, random.Random(42))
    second_random = RandomSafe().choose(state, PRIOR, random.Random(42))
    assert first_random == second_random

    first_bayesian = BayesianGreedy().choose(state, PRIOR, random.Random(42))
    second_bayesian = BayesianGreedy().choose(state, PRIOR, random.Random(42))
    assert first_bayesian == second_bayesian


def test_strategy_combines_cash_out_before_continuation() -> None:
    state = _constrained_state()
    cash_now = Strategy(
        first_click=CornerFirst(),
        continuation=BayesianGreedy(),
        cash_out=CashOutAt(1),
    )
    keep_playing = Strategy(
        first_click=CornerFirst(),
        continuation=BayesianGreedy(),
        cash_out=NeverCashOut(),
    )

    assert isinstance(cash_now.choose_move(state, random.Random(0)), CashOut)
    assert isinstance(keep_playing.choose_move(state, random.Random(0)), Click)


def test_cash_out_at_value_uses_the_banked_value_over_bet() -> None:
    board = _constrained_state().to_solver_board()
    state = _StaticRoundState(board, Decimal("0"), Decimal("250"))

    assert CashOutAtValue(Decimal("2.5")).should_cash_out(cast(RoundState, state), PRIOR) is True
    assert CashOutAtValue(Decimal("2.6")).should_cash_out(cast(RoundState, state), PRIOR) is False


def test_cash_out_at_value_rejects_negative_thresholds() -> None:
    with pytest.raises(ValueError, match="value_multiple"):
        CashOutAtValue(Decimal("-0.1"))
