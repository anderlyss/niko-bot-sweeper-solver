"""Minimal POMCP policy for the live sweeper game.

This is a research prototype, not the exact POMDP optimum. It samples the current belief from
the visible board, builds a small UCT tree over click/cash-out actions, and uses a cheap
BayesianGreedy + EVGreedyCashOut rollout. The policy never reads the true generated mine or
reward set; all worlds are constructed from :class:`MineBeliefSampler` particles and the
visible board.

The tree is intentionally object-based and small. It exists to test whether approximate
lookahead can beat the H6-aware heuristic before any Numba rewrite. Branching, simulation
budgets, and rollout depth are deliberately configurable so a pilot can measure quality and
runtime first.
"""

from __future__ import annotations

import math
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

DEFAULT_POMCP_WORLDS = 64
DEFAULT_POMCP_SIMULATIONS = 256
DEFAULT_POMCP_MAX_DEPTH = 16
DEFAULT_POMCP_MAX_ROLLOUT_STEPS = 16
DEFAULT_POMCP_EXPLORATION = 1.4

Observation = tuple[object, ...]
_NodeKey = tuple[Move, Observation]
_CacheKey = tuple[int, tuple[CellCoord, ...], Decimal, object]


@dataclass(frozen=True, slots=True)
class POMCPDecision:
    """The chosen move and its estimated mean final net."""

    move: Move
    best_click: CellCoord | None
    mean_net: Decimal


@dataclass(slots=True)
class _Node:
    visits: int = 0
    value: Decimal = Decimal(0)
    action_visits: dict[Move, int] = field(default_factory=dict)
    action_values: dict[Move, Decimal] = field(default_factory=dict)
    children: dict[_NodeKey, _Node] = field(default_factory=dict)


@dataclass
class POMCPPolicy:
    """Approximate POMDP planning with particle beliefs and UCT.

    The policy implements both :class:`ContinuationPolicy` and :class:`CashOutPolicy`, so the
    simulator asks it once per decision. It caches the result for the immediately following
    ``should_cash_out``/``choose`` pair. Root particles come from the injected sampler, which must
    receive only :meth:`RoundState.to_solver_board`. Hidden rewards are sampled for each particle
    from the fitted reward config, exactly as in PIMC.

    This is not POMCP with root-tree reuse across decisions yet. Every decision rebuilds a small
    root particle set and tree. That is slower but keeps the first correctness prototype simple.

    Args:
        worlds: Maximum number of root particles used per decision.
        simulations: UCT simulations per decision.
        max_depth: Maximum tree depth; reaching it cashes out.
        max_rollout_steps: Maximum steps in each heuristic rollout.
        max_actions: Optional root action cap by lowest H6 mine probability. Cash-out is always
            added; deeper nodes reuse the same candidate set until it is exhausted.
        exploration: UCT exploration constant.
        mine_prior: P(8), P(9) prior passed to the default sampler and fallback.
        seed: Seed for the policy RNG and default sampler.
        sampler: Optional visible-board belief sampler.
        rollout_continuation: Cheap continuation used inside rollouts.
        rollout_cash_out: Cheap cash-out policy used inside rollouts.
        fallback_continuation: Policy used when no particles are available.
        fallback_cash_out: Cash-out policy used when no particles are available.

    Raises:
        ValueError: If any budget is below its minimum or the exploration constant is invalid.
    """

    worlds: int = DEFAULT_POMCP_WORLDS
    simulations: int = DEFAULT_POMCP_SIMULATIONS
    max_depth: int = DEFAULT_POMCP_MAX_DEPTH
    max_rollout_steps: int = DEFAULT_POMCP_MAX_ROLLOUT_STEPS
    max_actions: int | None = None
    exploration: float = DEFAULT_POMCP_EXPLORATION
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
    _cached_decision: POMCPDecision | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.worlds < 1:
            raise ValueError("worlds must be at least 1")
        if self.simulations < 1:
            raise ValueError("simulations must be at least 1")
        if self.max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if self.max_rollout_steps < 1:
            raise ValueError("max_rollout_steps must be at least 1")
        if self.max_actions is not None and self.max_actions < 1:
            raise ValueError("max_actions must be positive when set")
        if not math.isfinite(self.exploration) or self.exploration <= 0.0:
            raise ValueError("exploration must be finite and positive")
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
        return (
            f"pomcp_w{self.worlds}_s{self.simulations}_d{self.max_depth}_r{self.max_rollout_steps}"
        )

    def should_cash_out(
        self,
        state: RoundState,
        _mine_prior: tuple[float, float],
    ) -> bool:
        """Return whether the POMCP root action is cash-out."""
        return isinstance(self.decide(state, self._rng).move, CashOut)

    def choose(
        self,
        state: RoundState,
        _mine_prior: tuple[float, float],
        rng: random.Random,
    ) -> CellCoord:
        """Return the root click, or a safe fallback if POMCP prefers cash-out."""
        decision = self.decide(state, rng)
        if isinstance(decision.move, Click):
            return decision.move.cell
        if decision.best_click is not None:
            return decision.best_click
        return self.fallback_continuation.choose(state, self.mine_prior, rng)

    def decide(self, state: RoundState, rng: random.Random) -> POMCPDecision:
        """Plan and cache one decision for ``state``."""
        if state.is_over:
            return POMCPDecision(CashOut(), None, state.net)
        key: _CacheKey = (id(state), state.hidden_cells, state.cash_out_value, state.end_reason)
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

    def _evaluate(self, state: RoundState, rng: random.Random) -> POMCPDecision:
        hidden = state.hidden_cells
        if not hidden:
            return POMCPDecision(CashOut(), None, state.net)

        samples, worlds = self._root_worlds(state, rng)
        if not worlds:
            return self._fallback_decision(state, rng)
        candidates = self._candidate_cells(state, samples)

        root = _Node()
        for _ in range(self.simulations):
            self._simulate(root, rng.choice(worlds).clone(), 0, rng, candidates)

        if not root.action_visits:
            return self._fallback_decision(state, rng)

        best_action = self._best_action(root)
        best_click = self._best_click(root)
        best_value = root.action_values[best_action] / Decimal(root.action_visits[best_action])
        return POMCPDecision(best_action, best_click, best_value)

    def _root_worlds(
        self,
        state: RoundState,
        rng: random.Random,
    ) -> tuple[tuple[MineSample, ...], tuple[RoundState, ...]]:
        if self.sampler is None:  # pragma: no cover - guaranteed by __post_init__
            return (), ()
        samples = tuple(self.sampler.sample(state.to_solver_board(), rng))
        if not samples:
            return (), ()
        selected = self._select_worlds(samples)
        worlds: list[RoundState] = []
        for sample in selected:
            hidden_rewards = self._sample_hidden_rewards(
                state,
                sample,
                rng,
            )
            worlds.append(state.clone_with_world(sample.mines, hidden_rewards))
        return selected, tuple(worlds)

    def _candidate_cells(
        self,
        state: RoundState,
        samples: tuple[MineSample, ...],
    ) -> frozenset[CellCoord]:
        hidden = state.hidden_cells
        if self.max_actions is None or len(hidden) <= self.max_actions:
            return frozenset(hidden)
        probabilities = smoothed_mine_probabilities(
            samples,
            hidden,
            self.probability_prior_strength,
        )
        return frozenset(
            sorted(hidden, key=lambda coord: (probabilities[coord], coord.index))[
                : self.max_actions
            ]
        )

    def _select_worlds(self, samples: tuple[MineSample, ...]) -> tuple[MineSample, ...]:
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

    def _simulate(
        self,
        node: _Node,
        state: RoundState,
        depth: int,
        rng: random.Random,
        candidates: frozenset[CellCoord],
    ) -> Decimal:
        if state.is_over:
            return state.net
        if depth >= self.max_depth:
            state.cash_out()
            return state.net

        actions = self._available_actions(state, candidates)
        action = self._select_action(node, actions, rng)
        value: Decimal
        if isinstance(action, CashOut):
            state.cash_out()
            value = state.net
            observation: Observation = ("terminal", "cash_out")
            child = None
        else:
            state.reveal(action.cell)
            if state.is_over:
                value = state.net
                observation = (
                    "terminal",
                    state.end_reason.value if state.end_reason else "unknown",
                )
                child = None
            else:
                observation = self._observation(state, action.cell)
                key = (action, observation)
                child = node.children.get(key)
                if child is None:
                    child = _Node(visits=1, value=self._rollout(state, rng))
                    node.children[key] = child
                    value = child.value
                else:
                    value = self._simulate(child, state, depth + 1, rng, candidates)

        node.visits += 1
        node.value += value
        node.action_visits[action] = node.action_visits.get(action, 0) + 1
        node.action_values[action] = node.action_values.get(action, Decimal(0)) + value
        return value

    def _available_actions(
        self,
        state: RoundState,
        candidates: frozenset[CellCoord],
    ) -> tuple[Move, ...]:
        cells = tuple(coord for coord in state.hidden_cells if coord in candidates)
        if not cells:
            cells = state.hidden_cells
        return (*tuple(Click(coord) for coord in cells), CashOut())

    def _select_action(
        self,
        node: _Node,
        actions: tuple[Move, ...],
        rng: random.Random,
    ) -> Move:
        unvisited = [action for action in actions if node.action_visits.get(action, 0) == 0]
        if unvisited:
            return rng.choice(unvisited)
        log_visits = math.log(max(1, node.visits))
        return max(
            actions,
            key=lambda action: (
                float(self._action_mean(node, action))
                + self.exploration * math.sqrt(log_visits / node.action_visits[action]),
                isinstance(action, CashOut),
            ),
        )

    def _best_action(self, node: _Node) -> Move:
        return max(
            node.action_visits,
            key=lambda action: (
                self._action_mean(node, action),
                node.action_visits[action],
                isinstance(action, CashOut),
            ),
        )

    def _best_click(self, node: _Node) -> CellCoord | None:
        clicks: list[Click] = [action for action in node.action_visits if isinstance(action, Click)]
        if not clicks:
            return None
        best = max(
            clicks,
            key=lambda action: (
                self._action_mean(node, action),
                node.action_visits[action],
            ),
        )
        return best.cell

    @staticmethod
    def _action_mean(node: _Node, action: Move) -> Decimal:
        visits = node.action_visits[action]
        return node.action_values[action] / Decimal(visits)

    def _observation(self, state: RoundState, coord: CellCoord) -> Observation:
        cell = state.to_solver_board().cells[coord.index]
        return (
            "safe",
            coord.index,
            cell.adjacent_mines,
            cell.reward.value if cell.reward is not None else None,
        )

    def _rollout(self, state: RoundState, rng: random.Random) -> Decimal:
        for _ in range(self.max_rollout_steps):
            if state.is_over:
                return state.net
            if self.rollout_cash_out.should_cash_out(state, self.mine_prior):
                state.cash_out()
                return state.net
            coord = self.rollout_continuation.choose(state, self.mine_prior, rng)
            state.reveal(coord)
        if not state.is_over:
            state.cash_out()
        return state.net

    def _fallback_decision(self, state: RoundState, rng: random.Random) -> POMCPDecision:
        if self.fallback_cash_out.should_cash_out(state, self.mine_prior):
            return POMCPDecision(CashOut(), None, state.cash_out_value - state.bet)
        click = self.fallback_continuation.choose(state, self.mine_prior, rng)
        return POMCPDecision(Click(click), click, state.cash_out_value - state.bet)


__all__ = [
    "DEFAULT_POMCP_EXPLORATION",
    "DEFAULT_POMCP_MAX_DEPTH",
    "DEFAULT_POMCP_MAX_ROLLOUT_STEPS",
    "DEFAULT_POMCP_SIMULATIONS",
    "DEFAULT_POMCP_WORLDS",
    "POMCPDecision",
    "POMCPPolicy",
]
