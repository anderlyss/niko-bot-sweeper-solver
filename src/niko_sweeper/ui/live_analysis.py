"""Qt-free live-board analysis backed by the H8-aware MCMC belief.

The helper consumes only the player-visible :class:`~niko_sweeper.domain.board.Board`. It never
accepts a generated round, so it cannot read the true mine placement. When the sampler cannot
produce a particle set it falls back to the exact visible-number solver and labels the result
``exact_fallback``.

The default sampler is :class:`~niko_sweeper.simulator.belief.H8MCMCSampler`, which models the
2026-12-10 mixed 8/9-mine era (H7 connectivity plus a soft mine-edge penalty). The legacy H6
sampler can still be injected for tests or historical boards. Cash-out uses the mixed 8/9
per-bet reward model fitted on the 2026-12-11 sample; the legacy and all-8 configs remain
available for historical boards. The live current_reward is treated as the party's cash-out
value (base already included by the game). This is decision support, not a guarantee: H8
probabilities are approximate and the user-supplied amount can be wrong.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum
from threading import Lock
from time import perf_counter
from typing import Final, Literal, Protocol, TypeGuard

from niko_sweeper.analytics.new_era import NEW_ERA_MIXED_REWARD_CONFIG
from niko_sweeper.domain.board import Board, CellCoord
from niko_sweeper.domain.enums import CellState
from niko_sweeper.simulator.belief import (
    DEFAULT_H8_EDGE_LAMBDA,
    DEFAULT_H8_MINE_PRIOR,
    DEFAULT_PROBABILITY_PRIOR_STRENGTH,
    H8MCMCSampler,
    MineSample,
    smoothed_mine_probabilities,
)
from niko_sweeper.simulator.types import RewardPayoutConfig
from niko_sweeper.solver import SolveRequest, solve

# The 2026-12-10 live version again generates both 8- and 9-mine boards. The live belief and the
# exact fallback both use the mixed prior, so neither is pinned to eight. ``None`` lets the
# fallback solver consider every feasible total with the supplied prior.
DEFAULT_LIVE_MINE_COUNT: Final[int | None] = None
DEFAULT_LIVE_MINE_PRIOR: Final[tuple[float, float]] = DEFAULT_H8_MINE_PRIOR
# Mixed 8/9 payout fit from the 2026-12-11 sample. The legacy 1.18 fit and the all-8/all-9
# new-era configs remain available in analytics/profitability; the live board receives the
# cash-out value from the game, so base is already inside current_reward.
DEFAULT_LIVE_REWARD_CONFIG: Final = NEW_ERA_MIXED_REWARD_CONFIG
DEFAULT_LIVE_SEED: Final = 0
DEFAULT_LIVE_MCMC_BURN_IN: Final = 500
DEFAULT_LIVE_MCMC_THINNING: Final = 5
DEFAULT_LIVE_MCMC_CHAINS: Final = 4
DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA: Final = DEFAULT_H8_EDGE_LAMBDA
_MAJORITY_PROBABILITY = 0.5


class LiveStrategy(StrEnum):
    """One of the four tested live click/cash-out strategies.

    The ``H8_AWARE_*`` variants click the hidden cell with the lowest smoothed H8 mine
    probability. The ``H8_EV_*`` variants evaluate every hidden click with the same one-step
    value as :class:`~niko_sweeper.simulator.strategy.H6EVAction`::

        survival * (current_reward + mean_safe_reward) + perfect_probability * perfect_bonus

    and choose the highest, using the mixed 8/9 fitted reward model. ``H8 EV`` is still one-step
    lookahead, not a POMDP and not a guarantee. The particle count is the post-thinning sample
    budget handed to the H8 sampler.
    """

    H8_AWARE_200 = "h8_aware_200"
    H8_AWARE_1000 = "h8_aware_1000"
    H8_EV_200 = "h8_ev_200"
    H8_EV_1000 = "h8_ev_1000"

    @property
    def label(self) -> str:
        """Return the human-readable dropdown label."""
        return _STRATEGY_LABELS[self]

    @property
    def sample_count(self) -> int:
        """Return the particle budget for this strategy."""
        return _STRATEGY_SAMPLE_COUNTS[self]

    @property
    def uses_ev(self) -> bool:
        """Return whether this strategy chooses the click by one-step expected value."""
        return self in (LiveStrategy.H8_EV_200, LiveStrategy.H8_EV_1000)


_STRATEGY_LABELS: Final[dict[LiveStrategy, str]] = {
    LiveStrategy.H8_AWARE_200: "H8-aware (200 particles)",
    LiveStrategy.H8_AWARE_1000: "H8-aware (1,000 particles)",
    LiveStrategy.H8_EV_200: "H8 EV (200 particles)",
    LiveStrategy.H8_EV_1000: "H8 EV (1,000 particles)",
}
_STRATEGY_SAMPLE_COUNTS: Final[dict[LiveStrategy, int]] = {
    LiveStrategy.H8_AWARE_200: 200,
    LiveStrategy.H8_AWARE_1000: 1000,
    LiveStrategy.H8_EV_200: 200,
    LiveStrategy.H8_EV_1000: 1000,
}
DEFAULT_LIVE_STRATEGY: Final = LiveStrategy.H8_AWARE_200
LIVE_STRATEGIES: Final[tuple[LiveStrategy, ...]] = (
    LiveStrategy.H8_AWARE_200,
    LiveStrategy.H8_AWARE_1000,
    LiveStrategy.H8_EV_200,
    LiveStrategy.H8_EV_1000,
)

AnalysisMethod = Literal["h8_mcmc", "exact_fallback"]


class _LiveSampler(Protocol):
    """Visible-board sampler shared by H8 and the injectable legacy H6 belief."""

    def sample(
        self,
        board: Board,
        rng: random.Random | None = None,
    ) -> Sequence[MineSample]: ...


@dataclass(frozen=True, slots=True)
class CashOutHint:
    """Approximate comparison between cashing out and taking the best click.

    ``continue_value`` is ``survival * (current_reward + mean_reward)`` plus the perfect-clear
    upside. All monetary fields are :class:`~decimal.Decimal`.
    """

    recommend_cash_out: bool
    current_reward: Decimal
    continue_value: Decimal
    mean_reward: Decimal
    perfect_bonus: Decimal
    perfect_probability: float


@dataclass(frozen=True, slots=True)
class LiveAnalysis:
    """Probabilities and recommendation for one visible live board.

    ``safe_count`` and ``mine_count`` classify hidden cells by the 50% threshold: below 50% is
    counted as likely safe, at or above 50% as likely mine. The classification is reported for
    orientation only; the full probabilities are authoritative.

    ``method`` is ``"h8_mcmc"`` when the MCMC sampler produced particles and
    ``"exact_fallback"`` when the exact visible-number solver was used instead. ``strategy`` is
    the live strategy that produced the click and the cash-out hint.
    """

    probabilities: dict[CellCoord, float]
    best_click: CellCoord | None
    best_survival: float | None
    safe_count: int
    mine_count: int
    method: AnalysisMethod
    elapsed_ms: float
    sample_count: int
    perfect_probability: float = 0.0
    cashout: CashOutHint | None = None
    strategy: LiveStrategy = DEFAULT_LIVE_STRATEGY

    @property
    def hidden_count(self) -> int:
        """Return the number of hidden cells that received a probability."""
        return len(self.probabilities)


# A visible cell's analysis inputs: coordinate, visibility, number, and reward. Confidence is
# deliberately excluded because it does not affect the solve but changes on every capture.
_CellFingerprint = tuple[int, int, str, int | None, str | None]


@dataclass(frozen=True, slots=True)
class LiveAnalysisKey:
    """Complete identity of one live analysis result.

    The key holds every visible input that changes the H8 result: the row-major cell states,
    numbers, and rewards plus the bet, current reward, and strategy. ``None`` money is distinct
    from a numeric amount, so unreadable OCR can never reuse a priced analysis.
    """

    cells: tuple[_CellFingerprint, ...]
    bet: Decimal | None
    current_reward: Decimal | None
    strategy: LiveStrategy

    @classmethod
    def from_board(
        cls,
        board: Board,
        *,
        bet: Decimal | None,
        current_reward: Decimal | None,
        strategy: LiveStrategy,
    ) -> LiveAnalysisKey:
        """Build the key for ``board`` and the supplied money/strategy inputs."""
        cells = tuple(
            (
                cell.coord.col,
                cell.coord.row,
                cell.state.value,
                cell.adjacent_mines,
                None if cell.reward is None else cell.reward.value,
            )
            for cell in board.cells
        )
        return cls(cells=cells, bet=bet, current_reward=current_reward, strategy=strategy)


class LiveAnalysisCache:
    """Thread-safe single-entry cache for the expensive H8 solve.

    The live overlay runs one scan worker at a time, but enter/exit and strategy changes clear
    the cache from the UI thread while a worker may be finishing. A lock keeps those accesses
    safe. Only the latest key/result is kept: a changed board or amount always overwrites the
    entry, so no earlier board can be shown for the current observation.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._key: LiveAnalysisKey | None = None
        self._analysis: LiveAnalysis | None = None

    def get(self, key: LiveAnalysisKey) -> LiveAnalysis | None:
        """Return the cached analysis for ``key``, or ``None`` on a miss."""
        with self._lock:
            if key == self._key:
                return self._analysis
            return None

    def store(self, key: LiveAnalysisKey, analysis: LiveAnalysis) -> None:
        """Replace the cached entry with ``analysis`` for ``key``."""
        with self._lock:
            self._key = key
            self._analysis = analysis

    def clear(self) -> None:
        """Drop the cached entry, forcing the next analysis to recompute."""
        with self._lock:
            self._key = None
            self._analysis = None


def _is_positive_money(value: Decimal | None) -> TypeGuard[Decimal]:
    return value is not None and value.is_finite() and value > 0


def _hidden_coords(board: Board) -> tuple[CellCoord, ...]:
    return tuple(cell.coord for cell in board.cells if cell.state is CellState.HIDDEN)


def _perfect_clear_counts(
    samples: Sequence[MineSample],
    hidden: tuple[CellCoord, ...],
) -> dict[CellCoord, int]:
    """Count the particles where each cell is the only remaining hidden safe cell."""
    counts = dict.fromkeys(hidden, 0)
    if not samples:
        return counts
    hidden_set = frozenset(hidden)
    for sample in samples:
        safe = hidden_set - sample.mines
        if len(safe) == 1:
            counts[next(iter(safe))] += 1
    return counts


def _select_click(  # noqa: PLR0913 - explicit analysis inputs
    strategy: LiveStrategy,
    probabilities: dict[CellCoord, float],
    hidden: tuple[CellCoord, ...],
    samples: Sequence[MineSample],
    *,
    bet: Decimal | None,
    current_reward: Decimal | None,
    reward_config: RewardPayoutConfig,
    fallback: tuple[CellCoord, float] | None = None,
) -> tuple[CellCoord, float, float]:
    """Return the recommended click with its survival and perfect-clear probabilities.

    H8-aware strategies pick the lowest smoothed mine probability. H8 EV strategies compare
    every click with the one-step H6EVAction value. When the money inputs are missing, EV cannot
    price the click, so it falls back to the highest survival (lowest mine probability) without
    inventing an amount. With no particles, the perfect-clear chance is zero. ``fallback`` lets
    the exact solver supply its own best click when particles are unavailable.
    """
    if fallback is not None:
        aware_click, aware_survival = fallback
    else:
        aware_click = min(hidden, key=lambda coord: (probabilities[coord], coord.index))
        aware_survival = 1.0 - probabilities[aware_click]
    perfect_counts = _perfect_clear_counts(samples, hidden)
    sample_total = len(samples)

    def perfect_probability(coord: CellCoord) -> float:
        return 0.0 if sample_total == 0 else perfect_counts[coord] / sample_total

    def survival(coord: CellCoord) -> float:
        return 1.0 - probabilities[coord]

    if not strategy.uses_ev:
        return aware_click, aware_survival, perfect_probability(aware_click)
    if not _is_positive_money(bet) or not _is_positive_money(current_reward):
        return aware_click, aware_survival, perfect_probability(aware_click)

    mean_reward = reward_config.to_reward_model(bet).mean_safe_reward
    perfect_bonus = reward_config.perfect_clear_bonus(bet)
    best_click = hidden[0]
    best_key: tuple[Decimal, int, float, int] | None = None
    for coord in hidden:
        probability = probabilities[coord]
        value = (
            Decimal(str(max(0.0, min(1.0, survival(coord))))) * (current_reward + mean_reward)
            + Decimal(str(perfect_probability(coord))) * perfect_bonus
        )
        key = (value, perfect_counts[coord], -probability, -coord.index)
        if best_key is None or key > best_key:
            best_key = key
            best_click = coord
    return best_click, survival(best_click), perfect_probability(best_click)


def cash_out_hint(
    *,
    bet: Decimal | None,
    current_reward: Decimal | None,
    best_survival: float | None,
    perfect_probability: float = 0.0,
    reward_config: RewardPayoutConfig = DEFAULT_LIVE_REWARD_CONFIG,
) -> CashOutHint | None:
    """Compare cashing out now with one more click.

    Args:
        bet: Positive bet amount, or ``None`` when the user has not supplied one.
        current_reward: Positive accumulated reward shown by the game, or ``None``.
        best_survival: Survival probability of the best hidden click, in ``0..1``.
        perfect_probability: Chance that this click finishes the board, in ``0..1``.
        reward_config: Fitted per-bet reward model. The live default is the mixed 8/9 fit.

    Returns:
        A :class:`CashOutHint`, or ``None`` when the bet, current reward, or survival is
        missing or not positive.

    The result is approximate: the reward fractions are fitted averages, and the survival and
    perfect-clear values come from a finite H8 particle set.
    """
    if not _is_positive_money(bet) or not _is_positive_money(current_reward):
        return None
    if best_survival is None:
        return None

    survival = Decimal(str(max(0.0, min(1.0, best_survival))))
    perfect = Decimal(str(max(0.0, min(1.0, perfect_probability))))
    mean_reward = reward_config.to_reward_model(bet).mean_safe_reward
    perfect_bonus = reward_config.perfect_clear_bonus(bet)
    continue_value = survival * (current_reward + mean_reward) + perfect * perfect_bonus
    return CashOutHint(
        recommend_cash_out=current_reward >= continue_value,
        current_reward=current_reward,
        continue_value=continue_value,
        mean_reward=mean_reward,
        perfect_bonus=perfect_bonus,
        perfect_probability=perfect_probability,
    )


def analyze_live_board(  # noqa: PLR0913 - explicit user-facing analysis inputs
    board: Board,
    *,
    bet: Decimal | None = None,
    current_reward: Decimal | None = None,
    mine_prior: tuple[float, float] = DEFAULT_LIVE_MINE_PRIOR,
    strategy: LiveStrategy = DEFAULT_LIVE_STRATEGY,
    sample_count: int | None = None,
    burn_in: int = DEFAULT_LIVE_MCMC_BURN_IN,
    thinning: int = DEFAULT_LIVE_MCMC_THINNING,
    chains: int = DEFAULT_LIVE_MCMC_CHAINS,
    soft_mine_edge_lambda: float = DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA,
    seed: int | None = DEFAULT_LIVE_SEED,
    probability_prior_strength: float = DEFAULT_PROBABILITY_PRIOR_STRENGTH,
    sampler: _LiveSampler | None = None,
    reward_config: RewardPayoutConfig = DEFAULT_LIVE_REWARD_CONFIG,
) -> LiveAnalysis:
    """Analyze a visible live board with the H8-aware MCMC belief.

    Args:
        board: Player-visible board. It is never combined with a true generated mine set.
        bet: Optional positive bet used only for the cash-out hint.
        current_reward: Optional positive accumulated reward used only for the cash-out hint.
        mine_prior: ``P(8)`` and ``P(9)`` used by both the H8 sampler and the exact fallback;
            defaults to the Laplace-smoothed 2026-12-11 mixed prior.
        strategy: Live click/cash-out strategy. Its particle budget is used unless
            ``sample_count`` is supplied explicitly.
        sample_count: Optional post-thinning MCMC sample override for tests and callers that
            need a fixed budget; when ``None`` the strategy's particle count is used.
        burn_in: MCMC steps discarded per chain.
        thinning: Keep every k-th post-burn-in state.
        chains: Independent MCMC chains.
        soft_mine_edge_lambda: H8 soft orthogonal mine-edge penalty.
        seed: Seed for reproducible sampling; ``None`` uses fresh entropy.
        probability_prior_strength: Beta smoothing strength for zero-frequency cells.
        sampler: Optional injected sampler for tests or the legacy H6 belief; defaults to a
            seeded :class:`H8MCMCSampler`.
        reward_config: Fitted per-bet reward model for the cash-out hint.

    Returns:
        A :class:`LiveAnalysis` with probabilities, best click, counts, method, timing, and an
        optional cash-out hint.

    Raises:
        SolverError: If the MCMC sampler yields no particles and the exact fallback also cannot
            solve the visible board.
        ValueError: If the fallback solver rejects the board or its inputs.
    """
    started = perf_counter()
    hidden = _hidden_coords(board)
    if not hidden:
        return LiveAnalysis(
            probabilities={},
            best_click=None,
            best_survival=None,
            safe_count=0,
            mine_count=0,
            method="exact_fallback",
            elapsed_ms=(perf_counter() - started) * 1000.0,
            sample_count=0,
            strategy=strategy,
        )

    active_sampler = sampler or H8MCMCSampler(
        sample_count=strategy.sample_count if sample_count is None else sample_count,
        burn_in=burn_in,
        thinning=thinning,
        chains=chains,
        mine_prior=mine_prior,
        soft_mine_edge_lambda=soft_mine_edge_lambda,
        seed=seed,
    )
    samples = active_sampler.sample(board)

    probabilities: dict[CellCoord, float]
    method: AnalysisMethod
    sample_count_used: int
    exact_fallback: tuple[CellCoord, float] | None = None
    if samples:
        probabilities = smoothed_mine_probabilities(
            samples,
            hidden,
            probability_prior_strength,
        )
        method = "h8_mcmc"
        sample_count_used = len(samples)
    else:
        result = solve(
            SolveRequest(
                board=board,
                mine_count=DEFAULT_LIVE_MINE_COUNT,
                mine_prior=mine_prior,
            )
        )
        probabilities = dict(result.probabilities)
        method = "exact_fallback"
        sample_count_used = 0
        if result.best_click is not None and result.best_click_survival is not None:
            exact_fallback = (result.best_click, result.best_click_survival)

    best_click, best_survival, perfect_probability = _select_click(
        strategy,
        probabilities,
        hidden,
        samples,
        bet=bet,
        current_reward=current_reward,
        reward_config=reward_config,
        fallback=exact_fallback,
    )

    safe_count = sum(
        1 for probability in probabilities.values() if probability < _MAJORITY_PROBABILITY
    )
    analysis = LiveAnalysis(
        probabilities=probabilities,
        best_click=best_click,
        best_survival=best_survival,
        safe_count=safe_count,
        mine_count=len(probabilities) - safe_count,
        method=method,
        elapsed_ms=(perf_counter() - started) * 1000.0,
        sample_count=sample_count_used,
        perfect_probability=perfect_probability,
        strategy=strategy,
    )
    hint = cash_out_hint(
        bet=bet,
        current_reward=current_reward,
        best_survival=analysis.best_survival,
        perfect_probability=analysis.perfect_probability,
        reward_config=reward_config,
    )
    return replace(analysis, cashout=hint)


__all__ = [
    "DEFAULT_LIVE_MCMC_BURN_IN",
    "DEFAULT_LIVE_MCMC_CHAINS",
    "DEFAULT_LIVE_MCMC_THINNING",
    "DEFAULT_LIVE_MINE_COUNT",
    "DEFAULT_LIVE_MINE_PRIOR",
    "DEFAULT_LIVE_REWARD_CONFIG",
    "DEFAULT_LIVE_SEED",
    "DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA",
    "DEFAULT_LIVE_STRATEGY",
    "LIVE_STRATEGIES",
    "AnalysisMethod",
    "CashOutHint",
    "LiveAnalysis",
    "LiveAnalysisCache",
    "LiveAnalysisKey",
    "LiveStrategy",
    "analyze_live_board",
    "cash_out_hint",
]
