"""Qt-free analytics orchestration used by the desktop Analytics screen.

The service loads games from the application database, resolves the observed bet, fits the
payout and generator models, and runs the seeded strategy simulations. It mirrors the report
pipeline but exposes plain data so the UI can render it without touching domain internals.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError

from niko_sweeper.analytics.features import FeatureDataset, GameEndReason
from niko_sweeper.analytics.generator_fitting import (
    GeneratorFitReport,
    ObservedBoard,
    compare_generator_hypotheses,
    laplace_mine_prior,
)
from niko_sweeper.analytics.payout import PayoutFitReport, fit_payout_models
from niko_sweeper.analytics.profitability import (
    ObservedProfitability,
    ProfitabilityConfig,
    RewardConfigFit,
    SimulatedProfitability,
    compute_observed_profitability,
    fit_reward_config,
    simulate_profitability,
)
from niko_sweeper.domain.game import MIN_BET, Game
from niko_sweeper.simulator.strategy import (
    BayesianGreedy,
    CashOutAt,
    CornerFirst,
    EVGreedyCashOut,
    NeverCashOut,
    Strategy,
)
from niko_sweeper.simulator.types import (
    GeneratorConfig,
    GeneratorHypothesis,
    RewardPayoutConfig,
)
from niko_sweeper.ui.app_context import AppContext

ProgressCallback = Callable[[str], None]

_CASH_OUT_THRESHOLD = 5
_DEFAULT_MINE_PRIOR = (0.5, 0.5)


class AnalyticsRequest(BaseModel):
    """User-controlled inputs for one analytics run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    games_per_hour: int = Field(default=20, ge=1, le=1000)
    simulations: int = Field(default=300, ge=1)
    seed: int = 0
    generator_simulations: int = Field(default=100, ge=1)


class AnalyticsSnapshot(BaseModel):
    """Everything the Analytics screen needs to render one completed analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    games: int = Field(ge=0)
    payout_known: int = Field(ge=0)
    bet: Decimal
    games_per_hour: int = Field(ge=1)
    seed: int
    simulations: int = Field(ge=1)
    end_reason_counts: dict[GameEndReason, int]
    payout_fit: PayoutFitReport
    reward_fit: RewardConfigFit
    generator_fit: GeneratorFitReport | None = None
    observed: ObservedProfitability | None = None
    simulated: tuple[SimulatedProfitability, ...] = ()
    observed_nets: tuple[Decimal, ...] = ()
    warnings: tuple[str, ...] = ()

    @field_validator("bet", mode="before")
    @classmethod
    def _validate_bet_type(cls, value: object) -> object:
        if isinstance(value, float):
            raise ValueError("bet must be a Decimal or a decimal string, never a float")
        return value

    @field_validator("observed_nets", mode="before")
    @classmethod
    def _validate_nets_type(cls, value: object) -> object:
        if isinstance(value, list | tuple):
            for item in value:
                if isinstance(item, float):
                    raise ValueError("net values must be Decimals, never floats")
            return tuple(value)
        return value


class AnalyticsRunner(Protocol):
    """Callable interface implemented by :class:`AnalyticsService` and test fakes."""

    def run(
        self,
        request: AnalyticsRequest,
        *,
        progress: ProgressCallback | None = None,
    ) -> AnalyticsSnapshot:
        """Run one analysis and return the snapshot or raise on unexpected failure."""
        ...


def _decimal_median(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / Decimal(2)


def resolve_modal_bet(dataset: FeatureDataset) -> Decimal:
    """Return the observed modal bet from payout-known games, ties broken by the median.

    Falls back to the minimum legal bet when no game has a resolved payout. The return value is
    the bet used for simulation, so it must always be a legal ``Decimal`` stake.
    """
    bets = [game.bet for game in dataset.games if game.payout_known]
    if not bets:
        return MIN_BET
    counts: dict[Decimal, int] = {}
    for bet in bets:
        counts[bet] = counts.get(bet, 0) + 1
    highest = max(counts.values())
    modes = [bet for bet, count in counts.items() if count == highest]
    if len(modes) == 1:
        return modes[0]
    return _decimal_median(modes)


def _strategy_list() -> list[Strategy]:
    return [
        Strategy(
            first_click=CornerFirst(),
            continuation=BayesianGreedy(),
            cash_out=NeverCashOut(),
        ),
        Strategy(
            first_click=CornerFirst(),
            continuation=BayesianGreedy(),
            cash_out=CashOutAt(_CASH_OUT_THRESHOLD),
        ),
        Strategy(
            first_click=CornerFirst(),
            continuation=BayesianGreedy(),
            cash_out=EVGreedyCashOut(),
        ),
    ]


class AnalyticsService:
    """Build an analytics snapshot from the AppContext SQLite database.

    The context is only used to locate and open the database; no Qt type is imported here. All
    failure modes degrade to warnings and a partial snapshot so the screen never crashes on an
    empty or half-populated database.
    """

    def __init__(self, context: AppContext) -> None:
        self._context = context

    def _load_games(self) -> tuple[list[Game], list[str]]:
        warnings: list[str] = []
        database_path = self._context.database_path
        if database_path is None:
            return [], ["No SQLite database file is configured; there are no games to analyze."]
        if not database_path.exists():
            return [], [f"No database found at {database_path}; import a recording first."]
        try:
            with self._context.repository() as repository:
                return list(repository.list_games()), warnings
        except (OSError, ValueError, SQLAlchemyError) as exc:
            return [], [f"Could not load games from the database: {exc}"]

    @staticmethod
    def _generator_section(
        games: Sequence[Game],
        seed: int,
        simulations_per_hypothesis: int,
        warnings: list[str],
    ) -> tuple[GeneratorFitReport | None, tuple[float, float]]:
        boards: list[ObservedBoard] = []
        skipped = 0
        for game in games:
            try:
                boards.append(ObservedBoard.from_game(game))
            except ValueError:
                skipped += 1
        if not boards:
            warnings.append("no boards with bomb cells; generator fitting was skipped")
            return None, _DEFAULT_MINE_PRIOR
        if skipped:
            noun = "board" if skipped == 1 else "boards"
            warnings.append(
                f"{skipped} {noun} without bomb cells were skipped for generator fitting"
            )
        try:
            report = compare_generator_hypotheses(
                boards,
                simulations_per_hypothesis=simulations_per_hypothesis,
                seed=seed,
            )
        except Exception as exc:  # a failed fit must not abort the analytics run
            warnings.append(f"generator fitting failed: {exc}")
            return None, laplace_mine_prior(boards)
        warnings.extend(report.warnings)
        return report, laplace_mine_prior(boards)

    @staticmethod
    def _simulation_section(  # noqa: PLR0913, PLR0917 - explicit scenario parameters
        reward_config: RewardPayoutConfig | None,
        mine_prior: tuple[float, float],
        generator_report: GeneratorFitReport | None,
        bet: Decimal,
        request: AnalyticsRequest,
        warnings: list[str],
    ) -> list[SimulatedProfitability]:
        if reward_config is None:
            warnings.append("no fitted reward config; simulated strategy comparison was skipped")
            return []
        if generator_report is not None and generator_report.selected_hypothesis is not None:
            hypothesis = generator_report.selected_hypothesis
            warnings.append(
                f"simulation uses selected hypothesis {hypothesis.value}; generator summary "
                "residuals remain"
            )
        elif generator_report is not None and generator_report.best_hypothesis is not None:
            hypothesis = generator_report.best_hypothesis
            warnings.append(
                f"simulation uses best-fitting hypothesis {hypothesis.value}; generator "
                "evidence may be inconclusive"
            )
        else:
            hypothesis = GeneratorHypothesis.H1
            warnings.append(
                "simulation uses default hypothesis H1 because no generator fit was available"
            )
        generator = GeneratorConfig(hypothesis=hypothesis, mine_prior=mine_prior)
        simulations: list[SimulatedProfitability] = []
        for strategy in _strategy_list():
            try:
                simulations.append(
                    simulate_profitability(
                        generator,
                        strategy,
                        reward_config,
                        ProfitabilityConfig(
                            bet=bet,
                            games_per_hour=request.games_per_hour,
                            simulations=request.simulations,
                            seed=request.seed,
                        ),
                    )
                )
            except Exception as exc:  # one failing strategy must not abort the run
                warnings.append(f"simulation failed for {strategy.name}: {exc}")
        return simulations

    def run(
        self,
        request: AnalyticsRequest,
        *,
        progress: ProgressCallback | None = None,
    ) -> AnalyticsSnapshot:
        """Load, fit, and simulate one dataset.

        Args:
            request: Games per hour, simulation count, seed, and generator simulation count.
            progress: Optional human-readable phase callback for the UI.

        Returns:
            A frozen snapshot, with warnings instead of exceptions for missing data or failed
            model fits.
        """
        warnings: list[str] = []
        _report_progress(progress, "Loading games from the database…")
        games, load_warnings = self._load_games()
        warnings.extend(load_warnings)

        dataset = FeatureDataset.from_games(games)
        bet = resolve_modal_bet(dataset)

        _report_progress(progress, "Fitting payout and reward models…")
        payout_fit = fit_payout_models(dataset)
        warnings.extend(payout_fit.warnings)
        reward_fit = fit_reward_config(dataset)
        warnings.extend(reward_fit.warnings)

        observed: ObservedProfitability | None = None
        if any(game.payout_known for game in dataset.games):
            try:
                observed = compute_observed_profitability(
                    dataset,
                    games_per_hour=request.games_per_hour,
                    seed=request.seed,
                )
            except Exception as exc:  # observed stats are optional
                warnings.append(f"observed profitability failed: {exc}")
        else:
            warnings.append("no payout-known games; observed profitability was skipped")

        _report_progress(progress, "Comparing generator hypotheses…")
        generator_fit, mine_prior = self._generator_section(
            games,
            request.seed,
            request.generator_simulations,
            warnings,
        )

        _report_progress(progress, "Running seeded strategy simulations…")
        simulated = self._simulation_section(
            reward_fit.config,
            mine_prior,
            generator_fit,
            bet,
            request,
            warnings,
        )

        nets = tuple(
            game.net for game in dataset.games if game.payout_known and game.net is not None
        )
        return AnalyticsSnapshot(
            games=len(dataset.games),
            payout_known=sum(game.payout_known for game in dataset.games),
            bet=bet,
            games_per_hour=request.games_per_hour,
            seed=request.seed,
            simulations=request.simulations,
            end_reason_counts=dataset.end_reason_counts,
            payout_fit=payout_fit,
            reward_fit=reward_fit,
            generator_fit=generator_fit,
            observed=observed,
            simulated=tuple(simulated),
            observed_nets=nets,
            warnings=tuple(warnings),
        )


def _report_progress(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


__all__ = [
    "AnalyticsRequest",
    "AnalyticsRunner",
    "AnalyticsService",
    "AnalyticsSnapshot",
    "ProgressCallback",
    "resolve_modal_bet",
]
