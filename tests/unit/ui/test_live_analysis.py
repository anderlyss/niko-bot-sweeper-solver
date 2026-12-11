from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

from niko_sweeper.analytics.new_era import NEW_ERA_MIXED_REWARD_CONFIG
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
from niko_sweeper.ui import live_analysis as live_analysis_module
from niko_sweeper.ui.live_analysis import (
    DEFAULT_LIVE_MCMC_BURN_IN,
    DEFAULT_LIVE_MCMC_CHAINS,
    DEFAULT_LIVE_MCMC_THINNING,
    DEFAULT_LIVE_MINE_COUNT,
    DEFAULT_LIVE_MINE_PRIOR,
    DEFAULT_LIVE_REWARD_CONFIG,
    DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA,
    DEFAULT_LIVE_STRATEGY,
    LIVE_STRATEGIES,
    LiveAnalysis,
    LiveAnalysisCache,
    LiveAnalysisKey,
    LiveStrategy,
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


@dataclass(frozen=True)
class _FakeSample:
    mines: frozenset[CellCoord]


class _FixedSampler:
    def __init__(self, samples: tuple[_FakeSample, ...]) -> None:
        self._samples = samples

    def sample(
        self,
        _board: Board,
        _rng: random.Random | None = None,
    ) -> tuple[_FakeSample, ...]:
        return self._samples


def _strategy_board() -> Board:
    hidden = {(0, 0), (1, 0), (2, 0)}
    cells = []
    for coord in all_coords():
        if (coord.col, coord.row) in hidden:
            cells.append(Cell(coord=coord, state=CellState.HIDDEN))
        else:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=0,
                    reward=RewardType.MONEY_BAG,
                )
            )
    return Board(cells=tuple(cells))


def _strategy_samples() -> tuple[_FakeSample, ...]:
    a = CellCoord(col=0, row=0)
    b = CellCoord(col=1, row=0)
    c = CellCoord(col=2, row=0)
    return (
        _FakeSample(frozenset({b})),
        _FakeSample(frozenset({b})),
        _FakeSample(frozenset({c})),
        _FakeSample(frozenset({a, c})),
    )


def test_live_rules_use_the_mixed_8_9_prior() -> None:
    assert DEFAULT_LIVE_MINE_COUNT is None
    assert DEFAULT_LIVE_MINE_PRIOR == (49 / 83, 34 / 83)


def test_live_defaults_use_h8_and_the_mixed_payout() -> None:
    assert DEFAULT_LIVE_REWARD_CONFIG is NEW_ERA_MIXED_REWARD_CONFIG
    assert DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA == 0.05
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


def test_live_strategies_expose_labels_particles_and_default() -> None:
    assert DEFAULT_LIVE_STRATEGY is LiveStrategy.H8_AWARE_200
    assert LIVE_STRATEGIES == (
        LiveStrategy.H8_AWARE_200,
        LiveStrategy.H8_AWARE_1000,
        LiveStrategy.H8_EV_200,
        LiveStrategy.H8_EV_1000,
    )
    assert [strategy.label for strategy in LIVE_STRATEGIES] == [
        "H8-aware (200 particles)",
        "H8-aware (1,000 particles)",
        "H8 EV (200 particles)",
        "H8 EV (1,000 particles)",
    ]
    assert [strategy.sample_count for strategy in LIVE_STRATEGIES] == [200, 1000, 200, 1000]
    assert [strategy.uses_ev for strategy in LIVE_STRATEGIES] == [False, False, True, True]


def test_strategy_particle_count_reaches_the_default_sampler(monkeypatch) -> None:
    seen: list[int] = []

    class RecordingSampler:
        def __init__(self, **kwargs: object) -> None:
            seen.append(cast(int, kwargs["sample_count"]))

        def sample(self, _board: Board, _rng: random.Random | None = None):
            return ()

    monkeypatch.setattr(live_analysis_module, "H8MCMCSampler", RecordingSampler)
    board = _board_with_zeroes()

    analyze_live_board(board, strategy=LiveStrategy.H8_EV_1000)
    analyze_live_board(board, strategy=LiveStrategy.H8_AWARE_1000, sample_count=7)
    analyze_live_board(board)

    assert seen == [1000, 7, 200]


def test_h8_ev_clicks_for_one_step_value_not_the_safest_cell() -> None:
    board = _strategy_board()
    sampler = cast(H8MCMCSampler, _FixedSampler(_strategy_samples()))
    aware = analyze_live_board(
        board,
        sampler=sampler,
        strategy=LiveStrategy.H8_AWARE_200,
    )
    ev = analyze_live_board(
        board,
        bet=Decimal("25000"),
        current_reward=Decimal("1"),
        sampler=sampler,
        strategy=LiveStrategy.H8_EV_200,
    )

    assert aware.best_click == CellCoord(col=0, row=0)
    assert ev.best_click == CellCoord(col=1, row=0)
    assert aware.strategy is LiveStrategy.H8_AWARE_200
    assert ev.strategy is LiveStrategy.H8_EV_200
    assert ev.cashout is not None
    assert ev.cashout.recommend_cash_out is False

    rich = analyze_live_board(
        board,
        bet=Decimal("25000"),
        current_reward=Decimal("1000000"),
        sampler=sampler,
        strategy=LiveStrategy.H8_EV_200,
    )
    assert rich.cashout is not None
    assert rich.cashout.recommend_cash_out is True


def test_h8_ev_without_current_reward_falls_back_to_highest_survival() -> None:
    board = _strategy_board()
    sampler = cast(H8MCMCSampler, _FixedSampler(_strategy_samples()))

    ev = analyze_live_board(
        board,
        bet=Decimal("25000"),
        current_reward=None,
        sampler=sampler,
        strategy=LiveStrategy.H8_EV_1000,
    )

    assert ev.best_click == CellCoord(col=0, row=0)
    assert ev.strategy is LiveStrategy.H8_EV_1000
    assert ev.cashout is None


def test_h8_ev_without_a_bet_falls_back_to_highest_survival() -> None:
    board = _strategy_board()
    sampler = cast(H8MCMCSampler, _FixedSampler(_strategy_samples()))

    ev = analyze_live_board(
        board,
        bet=None,
        current_reward=Decimal("100"),
        sampler=sampler,
        strategy=LiveStrategy.H8_EV_200,
    )

    assert ev.best_click == CellCoord(col=0, row=0)
    assert ev.cashout is None


def _single_cell_board(
    coord: CellCoord,
    *,
    adjacent_mines: int | None = 0,
    reward: RewardType | None = RewardType.MONEY_BAG,
) -> Board:
    cells = [
        Cell(coord=cell_coord, state=CellState.HIDDEN)
        if cell_coord != coord
        else Cell(
            coord=cell_coord,
            state=CellState.REVEALED,
            adjacent_mines=adjacent_mines,
            reward=reward,
        )
        for cell_coord in all_coords()
    ]
    return Board(cells=tuple(cells))


def _cached_analysis() -> LiveAnalysis:
    coord = CellCoord(col=0, row=0)
    return LiveAnalysis(
        probabilities={coord: 0.1},
        best_click=coord,
        best_survival=0.9,
        safe_count=1,
        mine_count=0,
        method="h8_mcmc",
        elapsed_ms=1.0,
        sample_count=10,
    )


def _key(
    board: Board,
    *,
    bet: Decimal | None = Decimal("100"),
    current_reward: Decimal | None = Decimal("47"),
    strategy: LiveStrategy = DEFAULT_LIVE_STRATEGY,
) -> LiveAnalysisKey:
    return LiveAnalysisKey.from_board(
        board,
        bet=bet,
        current_reward=current_reward,
        strategy=strategy,
    )


def test_live_analysis_key_distinguishes_every_analysis_input() -> None:
    base_board = _single_cell_board(CellCoord(col=0, row=0))
    base = _key(base_board)

    assert _key(base_board) == base
    assert _key(_single_cell_board(CellCoord(col=1, row=0))) != base
    assert _key(_single_cell_board(CellCoord(col=0, row=0), adjacent_mines=1)) != base
    assert (
        _key(
            _single_cell_board(CellCoord(col=0, row=0), reward=RewardType.DIAMOND),
        )
        != base
    )
    assert _key(base_board, bet=Decimal("101")) != base
    assert _key(base_board, bet=None) != base
    assert _key(base_board, current_reward=Decimal("48")) != base
    assert _key(base_board, current_reward=None) != base
    assert _key(base_board, strategy=LiveStrategy.H8_EV_200) != base


def test_live_analysis_cache_hits_the_same_key_and_clears() -> None:
    cache = LiveAnalysisCache()
    key = _key(_single_cell_board(CellCoord(col=0, row=0)))
    analysis = _cached_analysis()

    assert cache.get(key) is None
    cache.store(key, analysis)
    assert cache.get(key) is analysis
    assert cache.get(_key(_single_cell_board(CellCoord(col=1, row=0)))) is None

    cache.clear()
    assert cache.get(key) is None
