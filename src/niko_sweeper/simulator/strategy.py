"""Composable first-click, continuation, and cash-out policies."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol

from niko_sweeper.domain.board import CellCoord, all_coords
from niko_sweeper.simulator.belief import H6BeliefSampler, mine_probabilities
from niko_sweeper.simulator.state import RoundState
from niko_sweeper.simulator.types import GeneratorConfig, RewardPayoutConfig
from niko_sweeper.solver import SolveRequest, solve

_CORNERS = (
    CellCoord(col=0, row=0),
    CellCoord(col=3, row=0),
    CellCoord(col=0, row=6),
    CellCoord(col=3, row=6),
)


@dataclass(frozen=True)
class Click:
    """A player move that opens ``cell``."""

    cell: CellCoord


@dataclass(frozen=True)
class CashOut:
    """A player move that ends the round and pays the accumulated rewards."""


Move = Click | CashOut


class FirstClickPolicy(Protocol):
    """Chooses the first click before the board exists."""

    @property
    def name(self) -> str: ...

    def choose_first_click(self, rng: random.Random) -> CellCoord: ...


class ContinuationPolicy(Protocol):
    """Chooses the next cell to open from a running state.

    The solver always receives a belief prior, never the generated round's true mine count.
    """

    @property
    def name(self) -> str: ...

    def choose(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
        rng: random.Random,
    ) -> CellCoord: ...


class CashOutPolicy(Protocol):
    """Decides whether to stop after the current safe click."""

    @property
    def name(self) -> str: ...

    def should_cash_out(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
    ) -> bool: ...


@dataclass(frozen=True)
class CornerFirst:
    """Pick one of the four corners uniformly at random."""

    @property
    def name(self) -> str:
        return "corner_first"

    def choose_first_click(self, rng: random.Random) -> CellCoord:
        return rng.choice(_CORNERS)


@dataclass(frozen=True)
class FixedFirstClick:
    """Always click a configured cell first."""

    cell: CellCoord

    @property
    def name(self) -> str:
        return "fixed_first_click"

    def choose_first_click(self, _rng: random.Random) -> CellCoord:
        return self.cell


@dataclass(frozen=True)
class BayesianGreedy:
    """Click the hidden cell with the highest safe probability, using solver tie-breaking."""

    @property
    def name(self) -> str:
        return "bayesian_greedy"

    def choose(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
        _rng: random.Random,
    ) -> CellCoord:
        result = solve(SolveRequest(board=state.to_solver_board(), mine_prior=mine_prior))
        if result.best_click is None:
            raise RuntimeError("no hidden cell is available for a continuation click")
        return result.best_click


@dataclass(frozen=True)
class H6AwareGreedy:
    """Click the hidden cell with the lowest sampled H6 mine frequency.

    Every particle is generated from :meth:`RoundState.to_solver_board`; the policy never reads
    ``state.generated``, so the true mine set cannot leak into the decision. When sampling
    yields no particles (exhaustion or a contradictory visible board) it falls back to the
    exact :class:`BayesianGreedy`, which is also blind to the true mines. Ties are broken by the
    reward model's expected value and then row-major order.
    """

    sampler: H6BeliefSampler = field(default_factory=H6BeliefSampler)
    fallback: ContinuationPolicy = field(default_factory=BayesianGreedy)

    @property
    def name(self) -> str:
        return "h6_bayesian_greedy"

    def choose(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
        rng: random.Random,
    ) -> CellCoord:
        samples = self.sampler.sample(state.to_solver_board(), rng)
        hidden = state.hidden_cells
        probabilities = mine_probabilities(samples, hidden)
        if not probabilities:
            return self.fallback.choose(state, mine_prior, rng)

        mean_safe_reward = state.reward_config.to_reward_model(state.bet).mean_safe_reward
        best: CellCoord | None = None
        best_key: tuple[float, Decimal, int] | None = None
        for coord in hidden:
            mine_probability = probabilities[coord]
            expected_reward = (Decimal(1) - Decimal(str(mine_probability))) * mean_safe_reward
            key = (-mine_probability, expected_reward, -coord.index)
            if best_key is None or key > best_key:
                best = coord
                best_key = key
        if best is None:  # pragma: no cover - hidden is non-empty whenever probabilities exist
            raise RuntimeError("no hidden cell is available for a continuation click")
        return best


@dataclass(frozen=True)
class FullInfoSafe:
    """Cheating continuation that opens only cells known safe from the true board.

    This is an upper-bound oracle, never a real policy: it reads ``state.generated.mines`` and
    therefore has information no player can possess. It exists only to measure how much value
    perfect mine knowledge would add.
    """

    @property
    def name(self) -> str:
        return "full_info_safe"

    def choose(
        self,
        state: RoundState,
        _mine_prior: tuple[float, float],
        _rng: random.Random,
    ) -> CellCoord:
        for coord in state.hidden_cells:
            if coord not in state.generated.mines:
                return coord
        raise RuntimeError(
            "full-information oracle found no safe hidden cell; the round should already be a "
            "perfect clear"
        )


@dataclass(frozen=True)
class EVGreedy:
    """Click the cell with the highest immediate expected reward."""

    @property
    def name(self) -> str:
        return "ev_greedy"

    def choose(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
        _rng: random.Random,
    ) -> CellCoord:
        reward_model = state.reward_config.to_reward_model(state.bet)
        result = solve(
            SolveRequest(
                board=state.to_solver_board(),
                mine_prior=mine_prior,
                reward_model=reward_model,
            )
        )
        if not result.expected_rewards:
            raise RuntimeError("no hidden cell is available for a continuation click")

        best: CellCoord | None = None
        best_key: tuple[Decimal, float, int] | None = None
        for coord in state.hidden_cells:
            expected = result.expected_rewards[coord]
            key = (expected, -result.probabilities[coord], -coord.index)
            if best_key is None or key > best_key:
                best = coord
                best_key = key
        if best is None:  # pragma: no cover - guarded by the expected_rewards check
            raise RuntimeError("no hidden cell is available for a continuation click")
        return best


@dataclass(frozen=True)
class RandomSafe:
    """Pick uniformly among guaranteed-safe cells, falling back to any hidden cell."""

    @property
    def name(self) -> str:
        return "random_safe"

    def choose(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
        rng: random.Random,
    ) -> CellCoord:
        result = solve(SolveRequest(board=state.to_solver_board(), mine_prior=mine_prior))
        candidates = result.safe_cells or list(state.hidden_cells)
        if not candidates:
            raise RuntimeError("no hidden cell is available for a continuation click")
        return rng.choice(candidates)


@dataclass(frozen=True)
class NeverCashOut:
    """Keep playing until a bomb or a perfect clear."""

    @property
    def name(self) -> str:
        return "never_cash_out"

    def should_cash_out(
        self,
        _state: RoundState,
        _mine_prior: tuple[float, float],
    ) -> bool:
        return False


@dataclass(frozen=True)
class CashOutAt:
    """Cash out once at least ``opened_threshold`` cells are open."""

    opened_threshold: int

    def __post_init__(self) -> None:
        if self.opened_threshold < 1:
            raise ValueError("opened_threshold must be at least 1")

    @property
    def name(self) -> str:
        return f"cash_out_at_{self.opened_threshold}"

    def should_cash_out(
        self,
        state: RoundState,
        _mine_prior: tuple[float, float],
    ) -> bool:
        return state.opened_cells >= self.opened_threshold


@dataclass(frozen=True)
class EVGreedyCashOut:
    """One-step heuristic: stop when the banked payout beats continuing once.

    Continuing is valued as ``P(safe) * (cash_out_value + mean safe reward)``: a bomb forfeits
    everything, while a safe click adds one reward. ``cash_out_value`` includes the per-bet base
    and nine-mine bonus, so those are part of the banked amount. Future information is
    deliberately ignored.
    """

    @property
    def name(self) -> str:
        return "ev_greedy_cash_out"

    def should_cash_out(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
    ) -> bool:
        result = solve(SolveRequest(board=state.to_solver_board(), mine_prior=mine_prior))
        if result.best_click_survival is None:
            return True
        survival = Decimal(str(result.best_click_survival))
        mean_reward = state.reward_config.to_reward_model(state.bet).mean_safe_reward
        current = state.cash_out_value
        continue_value = survival * (current + mean_reward)
        return current >= continue_value


@dataclass(frozen=True)
class Strategy:
    """A complete policy: first click, continuation, and cash-out.

    ``mine_prior`` is the player's belief about the mine count. Simulation entry points align
    it with the generator prior before play; it is never replaced by the true mine count.
    """

    first_click: FirstClickPolicy
    continuation: ContinuationPolicy
    cash_out: CashOutPolicy
    mine_prior: tuple[float, float] = (0.5, 0.5)

    @property
    def name(self) -> str:
        return f"{self.first_click.name}+{self.continuation.name}+{self.cash_out.name}"

    def choose_first_click(self, rng: random.Random) -> CellCoord:
        """Return the first click location."""
        return self.first_click.choose_first_click(rng)

    def choose_move(self, state: RoundState, rng: random.Random) -> Move:
        """Return the next move, checking cash-out before any continuation click."""
        if self.cash_out.should_cash_out(state, self.mine_prior):
            return CashOut()
        return Click(self.continuation.choose(state, self.mine_prior, rng))


def evaluate_first_clicks(  # noqa: PLR0913, PLR0917 - explicit scenario parameters
    generator_config: GeneratorConfig,
    continuation: ContinuationPolicy,
    cash_out: CashOutPolicy,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    games_per_click: int,
    seed: int,
) -> list[tuple[CellCoord, Decimal, float]]:
    """Simulate every first click and rank them by mean net, then win rate.

    A win is a round with positive net. The result is sorted descending by mean net and, on
    ties, by win rate and row-major order, making the ranking fully deterministic.
    """
    # Local import keeps the module graph acyclic: montecarlo imports Strategy.
    from niko_sweeper.simulator.montecarlo import simulate_round  # noqa: PLC0415

    if games_per_click < 1:
        raise ValueError("games_per_click must be at least 1")

    evaluations: list[tuple[CellCoord, Decimal, float]] = []
    for coord in all_coords():
        strategy = Strategy(
            first_click=FixedFirstClick(coord),
            continuation=continuation,
            cash_out=cash_out,
            mine_prior=generator_config.mine_prior,
        )
        rng = random.Random(seed + coord.index)
        nets: list[Decimal] = []
        wins = 0
        for _ in range(games_per_click):
            result = simulate_round(
                generator_config,
                strategy,
                reward_config,
                bet,
                rng,
            )
            nets.append(result.net)
            if result.net > 0:
                wins += 1
        mean_net = sum(nets, Decimal(0)) / Decimal(games_per_click)
        win_rate = wins / games_per_click
        evaluations.append((coord, mean_net, win_rate))

    evaluations.sort(key=lambda item: (-item[1], -item[2], item[0].index))
    return evaluations
