from __future__ import annotations

import random
from decimal import Decimal
from typing import cast

from niko_sweeper.analytics.new_era import NEW_ERA_ALL8_REWARD_CONFIG
from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.simulator.belief import H6MCMCSampler, H8MCMCSample, H8MCMCSampler
from niko_sweeper.simulator.generator import generate_round
from niko_sweeper.simulator.state import RoundState
from niko_sweeper.simulator.strategy import H6AwareGreedy, H6EVCashOut
from niko_sweeper.simulator.types import (
    FirstClickMode,
    GeneratorConfig,
    GeneratorHypothesis,
)
from niko_sweeper.ui.live_analysis import (
    DEFAULT_LIVE_MCMC_BURN_IN,
    DEFAULT_LIVE_MCMC_CHAINS,
    DEFAULT_LIVE_MCMC_THINNING,
    DEFAULT_LIVE_MINE_COUNT,
    DEFAULT_LIVE_MINE_PRIOR,
    DEFAULT_LIVE_REWARD_CONFIG,
    DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA,
    analyze_live_board,
    cash_out_hint,
)

ZERO_COORDS = {(0, 6), (0, 5), (1, 5)}


def _board_with_zeroes() -> Board:
    cells = []
    for coord in all_coords():
        if (coord.col, coord.row) in ZERO_COORDS:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=0,
                    reward=RewardType.MONEY_BAG,
                )
            )
        else:
            cells.append(Cell(coord=coord, state=CellState.HIDDEN))
    return Board(cells=tuple(cells))


def _hidden_count(board: Board) -> int:
    return sum(cell.state is CellState.HIDDEN for cell in board.cells)


class _EmptySampler:
    def sample(
        self,
        _board: Board,
        _rng: random.Random | None = None,
    ) -> tuple[H8MCMCSample, ...]:
        return ()


class _RecordingSampler:
    def __init__(self) -> None:
        self.boards: list[Board] = []

    def sample(
        self,
        board: Board,
        _rng: random.Random | None = None,
    ) -> tuple[H8MCMCSample, ...]:
        self.boards.append(board)
        return ()


def test_live_rules_use_exactly_eight_mines() -> None:
    assert DEFAULT_LIVE_MINE_COUNT == 8
    assert DEFAULT_LIVE_MINE_PRIOR == (1.0, 0.0)


def test_live_defaults_use_h8_and_the_all8_payout() -> None:
    assert DEFAULT_LIVE_REWARD_CONFIG is NEW_ERA_ALL8_REWARD_CONFIG
    assert DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA == 0.45
    assert (
        DEFAULT_LIVE_MCMC_BURN_IN,
        DEFAULT_LIVE_MCMC_THINNING,
        DEFAULT_LIVE_MCMC_CHAINS,
    ) == (500, 5, 4)


def test_h8_analysis_uses_mcmc_probabilities_and_a_seed() -> None:
    board = _board_with_zeroes()

    first = analyze_live_board(board, sample_count=60, burn_in=60, seed=7)
    second = analyze_live_board(board, sample_count=60, burn_in=60, seed=7)

    assert first.method == "h8_mcmc"
    assert first.sample_count == 60
    assert first.hidden_count == _hidden_count(board)
    assert first.best_click is not None
    assert first.best_click in first.probabilities
    assert first.best_survival is not None
    assert first.best_survival == 1.0 - first.probabilities[first.best_click]
    assert first.safe_count + first.mine_count == first.hidden_count
    assert first.probabilities == second.probabilities
    assert first.best_click == second.best_click


def test_analysis_falls_back_to_exact_when_the_sampler_is_empty() -> None:
    board = _board_with_zeroes()
    sampler = cast(H8MCMCSampler, _EmptySampler())

    analysis = analyze_live_board(board, sampler=sampler)

    assert analysis.method == "exact_fallback"
    assert analysis.sample_count == 0
    assert analysis.probabilities
    assert analysis.best_click is not None
    assert analysis.hidden_count == _hidden_count(board)


def test_analysis_passes_only_the_visible_board_to_the_sampler() -> None:
    board = _board_with_zeroes()
    sampler = _RecordingSampler()

    analyze_live_board(board, sampler=cast(H8MCMCSampler, sampler))

    assert sampler.boards == [board]


def test_cash_out_hint_recommends_clicking_when_continuing_is_better() -> None:
    hint = cash_out_hint(
        bet=Decimal("1000"),
        current_reward=Decimal("10"),
        best_survival=1.0,
        perfect_probability=0.0,
    )

    assert hint is not None
    assert hint.recommend_cash_out is False
    expected_mean = DEFAULT_LIVE_REWARD_CONFIG.to_reward_model(Decimal("1000")).mean_safe_reward
    assert hint.mean_reward == expected_mean
    assert hint.continue_value == Decimal("10") + expected_mean


def test_cash_out_hint_recommends_cashing_out_when_survival_is_low() -> None:
    hint = cash_out_hint(
        bet=Decimal("1000"),
        current_reward=Decimal("100"),
        best_survival=0.1,
        perfect_probability=0.0,
    )

    assert hint is not None
    assert hint.recommend_cash_out is True
    expected_mean = DEFAULT_LIVE_REWARD_CONFIG.to_reward_model(Decimal("1000")).mean_safe_reward
    assert hint.continue_value == Decimal("0.1") * (Decimal("100") + expected_mean)


def test_cash_out_hint_includes_the_perfect_clear_upside() -> None:
    hint = cash_out_hint(
        bet=Decimal("1000"),
        current_reward=Decimal("10"),
        best_survival=1.0,
        perfect_probability=0.5,
    )

    assert hint is not None
    expected_mean = DEFAULT_LIVE_REWARD_CONFIG.to_reward_model(Decimal("1000")).mean_safe_reward
    assert hint.perfect_bonus == DEFAULT_LIVE_REWARD_CONFIG.perfect_clear_bonus(Decimal("1000"))
    assert hint.continue_value == (
        Decimal("10") + expected_mean + Decimal("0.5") * hint.perfect_bonus
    )


def test_cash_out_hint_requires_positive_bet_and_reward() -> None:
    assert cash_out_hint(bet=None, current_reward=Decimal("5"), best_survival=1.0) is None
    assert cash_out_hint(bet=Decimal("0"), current_reward=Decimal("5"), best_survival=1.0) is None
    assert cash_out_hint(bet=Decimal("10"), current_reward=None, best_survival=1.0) is None
    assert cash_out_hint(bet=Decimal("10"), current_reward=Decimal("-1"), best_survival=1.0) is None
    assert cash_out_hint(bet=Decimal("10"), current_reward=Decimal("5"), best_survival=None) is None


def test_analysis_only_adds_a_cash_out_hint_when_both_amounts_are_present() -> None:
    board = _board_with_zeroes()

    without_money = analyze_live_board(board, sample_count=40, burn_in=40, seed=3)
    with_money = analyze_live_board(
        board,
        bet=Decimal("1000"),
        current_reward=Decimal("1000000"),
        sample_count=40,
        burn_in=40,
        seed=3,
    )

    assert without_money.cashout is None
    assert with_money.cashout is not None
    assert with_money.cashout.recommend_cash_out is True


def test_live_analysis_accepts_the_legacy_h6_sampler() -> None:
    config = GeneratorConfig(
        hypothesis=GeneratorHypothesis.H6,
        mine_prior=DEFAULT_LIVE_MINE_PRIOR,
        soft_three_run_lambda=1.0,
    )
    generated = generate_round(
        config,
        next(iter(all_coords())),
        random.Random(21),
        diamond_probability=DEFAULT_LIVE_REWARD_CONFIG.diamond_probability,
    )
    bet = Decimal("25000")
    state = RoundState(
        generated,
        DEFAULT_LIVE_REWARD_CONFIG,
        bet,
        FirstClickMode.CLEAR_SET,
    )
    sampler = H6MCMCSampler(
        sample_count=120,
        burn_in=120,
        mine_prior=DEFAULT_LIVE_MINE_PRIOR,
        seed=0,
    )
    board = state.to_solver_board()
    live = analyze_live_board(
        board,
        bet=bet,
        current_reward=state.cash_out_value,
        sampler=sampler,
        sample_count=120,
        burn_in=120,
        seed=0,
        reward_config=DEFAULT_LIVE_REWARD_CONFIG,
    )
    simulated_click = H6AwareGreedy(sampler=sampler).choose(
        state,
        DEFAULT_LIVE_MINE_PRIOR,
        random.Random(0),
    )
    simulated_cash = H6EVCashOut(sampler=sampler).should_cash_out(
        state,
        DEFAULT_LIVE_MINE_PRIOR,
    )

    assert live.best_click == simulated_click
    assert live.cashout is not None
    assert live.cashout.recommend_cash_out is simulated_cash


def test_live_analysis_matches_simulated_h8_policy() -> None:
    config = GeneratorConfig(
        hypothesis=GeneratorHypothesis.H8,
        mine_prior=DEFAULT_LIVE_MINE_PRIOR,
        soft_mine_edge_lambda=DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA,
    )
    generated = generate_round(
        config,
        CellCoord(col=3, row=3),
        random.Random(21),
        diamond_probability=DEFAULT_LIVE_REWARD_CONFIG.diamond_probability,
    )
    bet = Decimal("25000")
    state = RoundState(
        generated,
        DEFAULT_LIVE_REWARD_CONFIG,
        bet,
        FirstClickMode.CLEAR_SET,
    )
    sampler = H8MCMCSampler(
        sample_count=120,
        burn_in=120,
        chains=2,
        soft_mine_edge_lambda=DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA,
        seed=0,
    )
    board = state.to_solver_board()
    live = analyze_live_board(
        board,
        bet=bet,
        current_reward=state.cash_out_value,
        sampler=sampler,
        sample_count=120,
        burn_in=120,
        seed=0,
        reward_config=DEFAULT_LIVE_REWARD_CONFIG,
    )
    simulated_click = H6AwareGreedy(sampler=sampler).choose(
        state,
        DEFAULT_LIVE_MINE_PRIOR,
        random.Random(0),
    )
    simulated_cash = H6EVCashOut(sampler=sampler).should_cash_out(
        state,
        DEFAULT_LIVE_MINE_PRIOR,
    )

    assert live.method == "h8_mcmc"
    assert live.best_click == simulated_click
    assert live.cashout is not None
    assert live.cashout.recommend_cash_out is simulated_cash
