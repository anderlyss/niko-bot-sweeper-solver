"""Composable first-click, continuation, and cash-out policies."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol

from niko_sweeper.domain.board import Board, CellCoord, all_coords
from niko_sweeper.simulator.belief import (
    DEFAULT_PROBABILITY_PRIOR_STRENGTH,
    H6MCMCSampler,
    MineSample,
    smoothed_mine_probabilities,
)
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


class MineBeliefSampler(Protocol):
    """A sampler that turns a visible board into mine-placement particles."""

    def sample(
        self,
        board: Board,
        rng: random.Random | None = None,
    ) -> Sequence[MineSample]: ...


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
    """Click the hidden cell with the lowest smoothed H6 mine probability.

    The default sampler is the Stage 5.8B MCMC belief; a 5.8A rejection sampler can be injected
    for reproduction. Every particle is derived from :meth:`RoundState.to_solver_board`; the
    policy never reads ``state.generated``, so the true mine set cannot leak into the decision.
    When sampling yields no particles (exhaustion or a contradictory visible board) it falls
    back to the exact :class:`BayesianGreedy`, which is also blind to the true mines. Ties are
    broken by the reward model's expected value and then row-major order.

    ``probability_prior_strength`` is the Beta prior strength applied to sampled frequencies; a
    larger value prevents a cell seen safe in every particle from being treated as exactly safe.
    """

    sampler: MineBeliefSampler = field(default_factory=H6MCMCSampler)
    fallback: ContinuationPolicy = field(default_factory=BayesianGreedy)
    probability_prior_strength: float = DEFAULT_PROBABILITY_PRIOR_STRENGTH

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
        probabilities = smoothed_mine_probabilities(
            samples,
            hidden,
            self.probability_prior_strength,
        )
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


@dataclass
class H6EVAction:
    """Choose the click or cash-out with the best one-step H6 expected value.

    This is the H6-aware v2 continuation: it uses one particle set per decision, evaluates every
    hidden cell by its particle survival and perfect-clear chance, and includes the fitted safe
    reward and perfect-clear bonus. It is still one-step, not a POMDP. The perfect probability
    is also the tie-breaker, so two equally valued clicks prefer the one that can finish the
    board.
    """

    sampler: MineBeliefSampler = field(default_factory=H6MCMCSampler)
    fallback_continuation: ContinuationPolicy = field(default_factory=BayesianGreedy)
    fallback_cash_out: CashOutPolicy | None = None
    probability_prior_strength: float = DEFAULT_PROBABILITY_PRIOR_STRENGTH
    seed: int = 0
    _rng: random.Random = field(init=False, repr=False)
    _cached_key: tuple[int, tuple[CellCoord, ...], Decimal, object] | None = field(
        default=None, init=False, repr=False
    )
    _cached_state: RoundState | None = field(default=None, init=False, repr=False)
    _cached_move: Move | None = field(default=None, init=False, repr=False)
    _cached_click: CellCoord | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.fallback_cash_out is None:
            self.fallback_cash_out = EVGreedyCashOut()
        self._rng = random.Random(self.seed)

    @property
    def name(self) -> str:
        return "h6_ev_action"

    def should_cash_out(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
    ) -> bool:
        """Return whether cash-out wins the one-step EV comparison."""
        move, _ = self._decide(state, self._rng, mine_prior)
        return isinstance(move, CashOut)

    def choose(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
        rng: random.Random,
    ) -> CellCoord:
        """Return the best EV click; if cash-out wins, return a fallback click."""
        move, click = self._decide(state, rng, mine_prior)
        if isinstance(move, Click):
            return move.cell
        if click is not None:
            return click
        return self.fallback_continuation.choose(state, mine_prior, rng)

    def _decide(
        self,
        state: RoundState,
        rng: random.Random,
        mine_prior: tuple[float, float],
    ) -> tuple[Move, CellCoord | None]:
        if state.is_over:
            return CashOut(), None
        hidden = state.hidden_cells
        if not hidden:
            return CashOut(), None
        key = (id(state), hidden, state.cash_out_value, state.end_reason)
        if (
            self._cached_state is state
            and self._cached_key == key
            and self._cached_move is not None
        ):
            return self._cached_move, self._cached_click

        samples = self.sampler.sample(state.to_solver_board(), rng)
        probabilities = smoothed_mine_probabilities(
            samples,
            hidden,
            self.probability_prior_strength,
        )
        if not probabilities:
            fallback_cash_out = self.fallback_cash_out
            if fallback_cash_out is None:
                fallback_cash_out = EVGreedyCashOut()
            fallback_move = (
                CashOut()
                if fallback_cash_out.should_cash_out(state, mine_prior)
                else Click(self.fallback_continuation.choose(state, mine_prior, rng))
            )
            fallback_click = fallback_move.cell if isinstance(fallback_move, Click) else None
            self._cache(state, key, fallback_move, fallback_click)
            return fallback_move, fallback_click

        current = state.cash_out_value
        mean_reward = state.reward_config.to_reward_model(state.bet).mean_safe_reward
        perfect_bonus = state.reward_config.perfect_clear_bonus(state.bet)
        hidden_set = frozenset(hidden)
        best_value = current
        best_click = hidden[0]
        best_key: tuple[Decimal, int, float, int] | None = None
        for coord in hidden:
            perfect_count = sum(
                coord not in sample.mines and len(hidden_set - sample.mines) == 1
                for sample in samples
            )
            perfect_probability = perfect_count / len(samples)
            survival = Decimal(str(1.0 - probabilities[coord]))
            value = (
                survival * (current + mean_reward)
                + Decimal(str(perfect_probability)) * perfect_bonus
            )
            click_key = (
                value,
                perfect_count,
                -probabilities[coord],
                -coord.index,
            )
            if best_key is None or click_key > best_key:
                best_key = click_key
                best_value = value
                best_click = coord

        move: Move = CashOut() if current >= best_value else Click(best_click)
        click = best_click if isinstance(move, Click) else None
        self._cache(state, key, move, click)
        return move, click

    def _cache(
        self,
        state: RoundState,
        key: tuple[int, tuple[CellCoord, ...], Decimal, object],
        move: Move,
        click: CellCoord | None,
    ) -> None:
        self._cached_state = state
        self._cached_key = key
        self._cached_move = move
        self._cached_click = click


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
class CashOutAtValue:
    """Cash out once ``cash_out_value / bet`` reaches ``value_multiple``.

    This is a banked-value threshold rather than an opened-cell count. A value of 1.0 means
    cash out as soon as the current payout would return the stake; values below 1.0 accept a
    loss to stop early.

    Raises:
        ValueError: If ``value_multiple`` is negative or not finite.
    """

    value_multiple: Decimal = Decimal("1.0")

    def __post_init__(self) -> None:
        if not self.value_multiple.is_finite() or self.value_multiple < 0:
            raise ValueError("value_multiple must be finite and non-negative")

    @property
    def name(self) -> str:
        return f"cash_out_at_value_{self.value_multiple}"

    def should_cash_out(
        self,
        state: RoundState,
        _mine_prior: tuple[float, float],
    ) -> bool:
        return state.cash_out_value >= self.value_multiple * state.bet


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
class H6EVCashOut:
    """Cash out using the same H6 belief as the continuation policy.

    The exact uniform-prior solver is replaced by the H6 particles for both survival and the
    perfect-clear chance. The continuation value is

        P(safe) * (cash_out_value + mean safe reward)
        + P(this click is the last safe hidden cell) * perfect_clear_bonus

    so the perfect-clear upside is included when the particle set can observe it. When no
    particles are available it falls back to :class:`EVGreedyCashOut`, which is also blind to the
    true mines.
    """

    sampler: MineBeliefSampler = field(default_factory=H6MCMCSampler)
    fallback: CashOutPolicy = field(default_factory=EVGreedyCashOut)
    probability_prior_strength: float = DEFAULT_PROBABILITY_PRIOR_STRENGTH

    @property
    def name(self) -> str:
        return "h6_ev_cash_out"

    def should_cash_out(
        self,
        state: RoundState,
        mine_prior: tuple[float, float],
    ) -> bool:
        hidden = state.hidden_cells
        samples = self.sampler.sample(state.to_solver_board())
        probabilities = smoothed_mine_probabilities(
            samples,
            hidden,
            self.probability_prior_strength,
        )
        if not probabilities:
            return self.fallback.should_cash_out(state, mine_prior)

        best = min(hidden, key=lambda coord: (probabilities[coord], coord.index))
        survival = Decimal(str(1.0 - probabilities[best]))
        hidden_set = frozenset(hidden)
        perfect_clears = sum(
            best not in sample.mines and len(hidden_set - sample.mines) == 1 for sample in samples
        )
        perfect_probability = Decimal(perfect_clears) / Decimal(len(samples))
        mean_reward = state.reward_config.to_reward_model(state.bet).mean_safe_reward
        perfect_bonus = state.reward_config.perfect_clear_bonus(state.bet)
        current = state.cash_out_value
        continue_value = survival * (current + mean_reward) + perfect_probability * perfect_bonus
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
