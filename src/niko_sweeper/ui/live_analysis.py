"""Qt-free live-board analysis backed by the H8-aware MCMC belief.

The helper consumes only the player-visible :class:`~niko_sweeper.domain.board.Board`. It never
accepts a generated round, so it cannot read the true mine placement. When the sampler cannot
produce a particle set it falls back to the exact visible-number solver and labels the result
``exact_fallback``.

The default sampler is :class:`~niko_sweeper.simulator.belief.H8MCMCSampler`, which models the
2026-12-07 all-8 era (H7 connectivity plus a soft mine-edge penalty). The legacy H6 sampler can
still be injected for tests or historical boards. Cash-out uses the all-8 fitted per-bet reward
model. The live current_reward is treated as the party's cash-out value (base already included
by the game). This is decision support, not a guarantee: H8 probabilities are approximate and
the user-supplied amount can be wrong.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from time import perf_counter
from typing import Final, Literal, Protocol, TypeGuard

from niko_sweeper.analytics.new_era import NEW_ERA_ALL8_REWARD_CONFIG
from niko_sweeper.domain.board import Board, CellCoord
from niko_sweeper.domain.enums import CellState
from niko_sweeper.simulator.belief import (
    DEFAULT_H8_EDGE_LAMBDA,
    DEFAULT_MCMC_SAMPLES,
    DEFAULT_PROBABILITY_PRIOR_STRENGTH,
    H8MCMCSampler,
    MineSample,
    smoothed_mine_probabilities,
)
from niko_sweeper.simulator.types import RewardPayoutConfig
from niko_sweeper.solver import SolveRequest, solve

# The live game has generated exactly 8 mines since the 2026-12-07 version change. Historical
# recordings still contain both 8- and 9-mine boards, so the solver and ingest layers keep
# supporting both; only the live belief is pinned to the current rule.
DEFAULT_LIVE_MINE_COUNT: Final = 8
DEFAULT_LIVE_MINE_PRIOR: Final[tuple[float, float]] = (1.0, 0.0)
# All-8 payout fit from the 2026-12-07 sample. The legacy 1.18 fit and the all-9 new-era config
# remain available in analytics/profitability; the live board receives the cash-out value from
# the game, so base is already inside current_reward.
DEFAULT_LIVE_REWARD_CONFIG: Final = NEW_ERA_ALL8_REWARD_CONFIG
DEFAULT_LIVE_SEED: Final = 0
DEFAULT_LIVE_MCMC_BURN_IN: Final = 500
DEFAULT_LIVE_MCMC_THINNING: Final = 5
DEFAULT_LIVE_MCMC_CHAINS: Final = 4
DEFAULT_LIVE_SOFT_MINE_EDGE_LAMBDA: Final = DEFAULT_H8_EDGE_LAMBDA
_MAJORITY_PROBABILITY = 0.5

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
    ``"exact_fallback"`` when the exact visible-number solver was used instead.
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

    @property
    def hidden_count(self) -> int:
        """Return the number of hidden cells that received a probability."""
        return len(self.probabilities)


def _is_positive_money(value: Decimal | None) -> TypeGuard[Decimal]:
    return value is not None and value.is_finite() and value > 0


def _hidden_coords(board: Board) -> tuple[CellCoord, ...]:
    return tuple(cell.coord for cell in board.cells if cell.state is CellState.HIDDEN)


def _perfect_clear_probability(
    samples: Sequence[MineSample],
    hidden: tuple[CellCoord, ...],
    best: CellCoord,
) -> float:
    if not samples:
        return 0.0
    hidden_set = frozenset(hidden)
    perfect_clears = sum(
        best not in sample.mines and len(hidden_set - sample.mines) == 1 for sample in samples
    )
    return perfect_clears / len(samples)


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
        reward_config: Fitted per-bet reward model. The live default is the all-8 fit.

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
    sample_count: int = DEFAULT_MCMC_SAMPLES,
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
        mine_prior: ``P(8)`` and ``P(9)`` for the exact fallback; defaults to the current live
            rule, which is exactly 8 mines. The H8 sampler itself always uses eight mines.
        sample_count: Post-thinning MCMC samples requested.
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
        )

    active_sampler = sampler or H8MCMCSampler(
        sample_count=sample_count,
        burn_in=burn_in,
        thinning=thinning,
        chains=chains,
        soft_mine_edge_lambda=soft_mine_edge_lambda,
        seed=seed,
    )
    samples = active_sampler.sample(board)

    probabilities: dict[CellCoord, float]
    best_click: CellCoord | None
    best_survival: float | None
    perfect_probability = 0.0
    if samples:
        probabilities = smoothed_mine_probabilities(
            samples,
            hidden,
            probability_prior_strength,
        )
        best_click = min(hidden, key=lambda coord: (probabilities[coord], coord.index))
        best_survival = 1.0 - probabilities[best_click]
        perfect_probability = _perfect_clear_probability(samples, hidden, best_click)
        method: AnalysisMethod = "h8_mcmc"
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
        best_click = result.best_click
        best_survival = result.best_click_survival
        method = "exact_fallback"
        sample_count_used = 0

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
    "AnalysisMethod",
    "CashOutHint",
    "LiveAnalysis",
    "analyze_live_board",
    "cash_out_hint",
]
