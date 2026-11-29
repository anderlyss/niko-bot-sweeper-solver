"""PIMC/lookahead continuation and cash-out policy.

The policy evaluates each decision over a small set of sampled worlds:

- cash out now at the current ``cash_out_value``;
- click each of the top-N candidate hidden cells.

For a click in a sampled world a mine is a terminal payout of zero. A safe click clones the
world state, opens the cell, and rolls out to the end with a fast base policy
(``BayesianGreedy`` + ``EVGreedyCashOut``). The action with the best mean final net is chosen.
No nested PIMC or MCMC is used inside the rollout.

Worlds come from a :class:`~niko_sweeper.simulator.belief.MineBeliefSampler` fed only with the
player-visible solver board. The policy never reads ``state.generated``; the true mine set is
not available to it. The explicit full-information oracle remains a separate, deliberately
cheating upper bound in :mod:`niko_sweeper.simulator.oracle`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from decimal import Decimal

from niko_sweeper.domain.board import CellCoord
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.simulator.belief import (
    DEFAULT_PROBABILITY_PRIOR_STRENGTH,
    H6MCMCSampler,
    MineSample,
    smoothed_mine_probabilities,
)
from niko_sweeper.simulator.state import RoundState
from niko_sweeper.simulator.strategy import (
    BayesianGreedy,
    CashOut,
    CashOutPolicy,
    Click,
    ContinuationPolicy,
    EVGreedyCashOut,
    MineBeliefSampler,
    Move,
)

DEFAULT_PIMC_WORLDS = 8
DEFAULT_PIMC_ACTIONS = 5
DEFAULT_PIMC_MAX_ROLLOUT_STEPS = 24

_CacheKey = tuple[int, tuple[CellCoord, ...], Decimal]


@dataclass(frozen=True)
class PIMCDecision:
    """The chosen action and the best evaluated click from one PIMC decision."""

    move: Move
    best_click: CellCoord | None
    mean_net: Decimal


@dataclass
class PIMCPolicy:
    """Choose a click or cash-out by averaging sampled-world rollouts.

    ``worlds`` is the number of H6 MCMC particles used for rollout evaluation and is also the
    default sampler size. When the sampler returns a larger particle set, the full set ranks
    candidates by smoothed mine probability and ``worlds`` particles are thinned evenly across
    it, which reduces the correlation between consecutive MCMC states. ``actions`` caps how many
    hidden cells are evaluated. ``max_rollout_steps`` bounds each base-policy rollout; a rollout
    that reaches the cap cashes out.

    The policy implements both :class:`ContinuationPolicy` and :class:`CashOutPolicy` so the
    simulator consults it once. ``should_cash_out`` computes and caches the decision for the
    current state, and the immediately following :meth:`choose` reuses it. The policy's own RNG
    is seeded by ``seed``; passing an RNG to :meth:`choose` is honoured only when no cached
    decision exists.

    Rollout hidden rewards are sampled per world from the reward config's diamond probability;
    opened rewards remain the actual known ones. This is a simulation approximation, documented
    in :meth:`RoundState.clone_with_world`.

    Raises:
        ValueError: If any budget is less than one.
    """

    worlds: int = DEFAULT_PIMC_WORLDS
    actions: int = DEFAULT_PIMC_ACTIONS
    max_rollout_steps: int = DEFAULT_PIMC_MAX_ROLLOUT_STEPS
    mine_prior: tuple[float, float] = (0.5, 0.5)
    seed: int = 0
    sampler: MineBeliefSampler | None = None
    probability_prior_strength: float = DEFAULT_PROBABILITY_PRIOR_STRENGTH
    rollout_continuation: ContinuationPolicy = field(default_factory=BayesianGreedy)
    rollout_cash_out: CashOutPolicy = field(default_factory=EVGreedyCashOut)
    fallback_continuation: ContinuationPolicy = field(default_factory=BayesianGreedy)
    fallback_cash_out: CashOutPolicy = field(default_factory=EVGreedyCashOut)
    _rng: random.Random = field(init=False, repr=False)
    _cached_key: _CacheKey | None = field(default=None, init=False, repr=False)
    _cached_state: RoundState | None = field(default=None, init=False, repr=False)
    _cached_decision: PIMCDecision | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.worlds < 1:
            raise ValueError("worlds must be at least 1")
        if self.actions < 1:
            raise ValueError("actions must be at least 1")
        if self.max_rollout_steps < 1:
            raise ValueError("max_rollout_steps must be at least 1")
        if self.sampler is None:
            self.sampler = H6MCMCSampler(
                sample_count=self.worlds,
                mine_prior=self.mine_prior,
                seed=self.seed,
            )
        self._rng = random.Random(self.seed)
        self._cached_key = None
        self._cached_state = None
        self._cached_decision = None

    @property
    def name(self) -> str:
        return f"pimc_w{self.worlds}_a{self.actions}_s{self.max_rollout_steps}"

    def should_cash_out(
        self,
        state: RoundState,
        _mine_prior: tuple[float, float],
    ) -> bool:
        """Return whether cashing out is the best mean action over the sampled worlds."""
        return isinstance(self.decide(state, self._rng).move, CashOut)

    def choose(
        self,
        state: RoundState,
        _mine_prior: tuple[float, float],
        rng: random.Random,
    ) -> CellCoord:
        """Return the best mean click.

        When PIMC prefers cashing out and the caller skipped :meth:`should_cash_out`, the best
        evaluated click is returned so this method still fulfils the continuation protocol.
        """
        decision = self.decide(state, rng)
        if isinstance(decision.move, Click):
            return decision.move.cell
        if decision.best_click is not None:
            return decision.best_click
        raise RuntimeError("PIMC found no clickable action while the round was running")

    def decide(self, state: RoundState, rng: random.Random) -> PIMCDecision:
        key: _CacheKey = (id(state), state.hidden_cells, state.cash_out_value)
        # Holding the state reference prevents id reuse from producing a stale cache hit for a
        # different round with the same opened cells and banked value.
        if (
            self._cached_state is state
            and self._cached_key == key
            and self._cached_decision is not None
        ):
            return self._cached_decision
        decision = self._evaluate(state, rng)
        self._cached_key = key
        self._cached_state = state
        self._cached_decision = decision
        return decision

    def _evaluate(self, state: RoundState, rng: random.Random) -> PIMCDecision:
        hidden = state.hidden_cells
        cash_net = state.cash_out_value - state.bet
        if not hidden:
            return PIMCDecision(CashOut(), None, cash_net)
        if self.sampler is None:  # pragma: no cover - guaranteed by __post_init__
            raise RuntimeError("PIMC sampler was not initialized")

        samples = tuple(self.sampler.sample(state.to_solver_board(), rng))
        if not samples:
            move = self._fallback_move(state, rng)
            fallback_click = move.cell if isinstance(move, Click) else None
            return PIMCDecision(move, fallback_click, cash_net)

        probabilities = smoothed_mine_probabilities(
            samples,
            hidden,
            self.probability_prior_strength,
        )
        candidates = sorted(
            hidden,
            key=lambda coord: (probabilities[coord], coord.index),
        )[: self.actions]

        world_samples = self._select_worlds(samples)
        world_states = tuple(
            state.clone_with_world(
                sample.mines,
                self._sample_hidden_rewards(state, sample, rng),
            )
            for sample in world_samples
        )

        best_move: Move = CashOut()
        best_click: CellCoord | None = None
        best_click_key: tuple[Decimal, float, int] | None = None
        # A cash-out has no mine risk, so its safety term is zero. A click ties with cash on
        # mean only when its sampled mine probability reaches zero; a click with risk loses the
        # tie. Row-major order breaks remaining click ties.
        best_key: tuple[Decimal, float, int, int] = (cash_net, 0.0, 1, 0)
        for coord in candidates:
            total = Decimal(0)
            for sample, world in zip(world_samples, world_states, strict=True):
                if coord in sample.mines:
                    total -= state.bet
                    continue
                trial = world.clone()
                trial.reveal(coord)
                self._rollout(trial, rng)
                total += trial.net
            mean_net = total / Decimal(len(world_samples))
            click_key = (mean_net, -probabilities[coord], -coord.index)
            if best_click_key is None or click_key > best_click_key:
                best_click = coord
                best_click_key = click_key
            key = (mean_net, -probabilities[coord], 0, -coord.index)
            if key > best_key:
                best_key = key
                best_move = Click(coord)
        return PIMCDecision(best_move, best_click, best_key[0])

    def _select_worlds(self, samples: tuple[MineSample, ...]) -> tuple[MineSample, ...]:
        """Return up to ``worlds`` particles spread evenly across the sampler output."""
        if len(samples) <= self.worlds:
            return samples
        if self.worlds == 1:
            return (samples[len(samples) // 2],)
        step = (len(samples) - 1) / (self.worlds - 1)
        return tuple(samples[round(index * step)] for index in range(self.worlds))

    def _sample_hidden_rewards(
        self,
        state: RoundState,
        sample: MineSample,
        rng: random.Random,
    ) -> dict[CellCoord, RewardType]:
        probability = state.reward_config.diamond_probability
        return {
            coord: (RewardType.DIAMOND if rng.random() < probability else RewardType.MONEY_BAG)
            for coord in state.hidden_cells
            if coord not in sample.mines
        }

    def _rollout(self, trial: RoundState, rng: random.Random) -> None:
        for _ in range(self.max_rollout_steps):
            if trial.is_over:
                return
            if self.rollout_cash_out.should_cash_out(trial, self.mine_prior):
                trial.cash_out()
                return
            coord = self.rollout_continuation.choose(trial, self.mine_prior, rng)
            trial.reveal(coord)
        if not trial.is_over:
            trial.cash_out()

    def _fallback_move(self, state: RoundState, rng: random.Random) -> Move:
        if self.fallback_cash_out.should_cash_out(state, self.mine_prior):
            return CashOut()
        return Click(self.fallback_continuation.choose(state, self.mine_prior, rng))


__all__ = [
    "DEFAULT_PIMC_ACTIONS",
    "DEFAULT_PIMC_MAX_ROLLOUT_STEPS",
    "DEFAULT_PIMC_WORLDS",
    "PIMCDecision",
    "PIMCPolicy",
]
