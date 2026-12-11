"""Reproducible Markdown report with charts and a JSON manifest."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from pydantic import BaseModel, ConfigDict, Field, field_validator

from niko_sweeper import __version__
from niko_sweeper.analytics.dataset import dataset_fingerprint
from niko_sweeper.analytics.features import (
    FeatureDataset,
    GameEndReason,
    all_safe_diamond_probability,
    all_safe_reward_counts,
)
from niko_sweeper.analytics.generator_fitting import (
    GeneratorEra,
    GeneratorFitReport,
    ObservedBoard,
    compare_generator_hypotheses,
    laplace_mine_prior,
)
from niko_sweeper.analytics.payout import (
    PayoutCandidate,
    PayoutFitReport,
    fit_payout_models,
    predict_payout,
)
from niko_sweeper.analytics.profitability import (
    DiamondComparison,
    MineNineComparison,
    ObservedProfitability,
    ProfitabilityConfig,
    RewardConfigFit,
    RewardFeatureMode,
    SimulatedProfitability,
    compute_observed_profitability,
    fit_reward_config,
    simulate_profitability,
)
from niko_sweeper.domain.game import MAX_BET, MIN_BET, Game
from niko_sweeper.simulator.strategy import (
    BayesianGreedy,
    CashOutAt,
    CornerFirst,
    EVGreedyCashOut,
    NeverCashOut,
    Strategy,
)
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis, RewardPayoutConfig

_CASH_OUT_THRESHOLD = 5
_DEFAULT_MINE_PRIOR = (0.5, 0.5)


def _reject_float_money(value: object) -> object:
    if isinstance(value, float):
        raise ValueError("money must be a Decimal or a decimal string, never a float")
    return value


class ReportConfig(BaseModel):
    """Inputs and reproducibility settings for a report run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str = "Niko Sweeper Analytics Report"
    out_dir: Path
    bet: Decimal | None = None
    games_per_hour: int = Field(default=20, ge=1)
    simulations: int = Field(default=500, ge=1)
    seed: int = 0
    generator_hypothesis: GeneratorHypothesis | None = None
    generator_era: GeneratorEra = "legacy"
    generator_simulations: int = Field(default=100, ge=1)
    payout_mode: RewardFeatureMode = RewardFeatureMode.LEGACY

    @field_validator("bet", mode="before")
    @classmethod
    def _validate_bet_type(cls, value: object) -> object:
        if value is None:
            return None
        return _reject_float_money(value)

    @field_validator("bet")
    @classmethod
    def _validate_bet_range(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        if not value.is_finite() or value < MIN_BET or value > MAX_BET:
            raise ValueError(f"bet must be between {MIN_BET} and {MAX_BET}")
        return value


class ReportResult(BaseModel):
    """Paths and warnings produced by :func:`build_report`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    out_dir: Path
    markdown_path: Path
    chart_paths: list[Path]
    manifest_path: Path
    warnings: list[str]


@dataclass(frozen=True)
class _ReportContext:
    games: Sequence[Game]
    dataset: FeatureDataset
    fingerprint: str
    config: ReportConfig
    payout: PayoutFitReport
    reward: RewardConfigFit
    observed: ObservedProfitability | None
    generator: GeneratorFitReport | None
    mine_prior: tuple[float, float]
    simulations: list[SimulatedProfitability]
    warnings: list[str]


def _decimal_median(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / Decimal(2)


def _resolve_bet(dataset: FeatureDataset) -> Decimal:
    """Return the observed modal bet, breaking ties by the median modal value.

    Falls back to the minimum legal bet when no game has a known payout.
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


def _best_candidate(payout: PayoutFitReport) -> PayoutCandidate | None:
    if payout.best_model is None:
        return None
    return next(candidate for candidate in payout.candidates if candidate.name == payout.best_model)


def _generator_section(
    games: Sequence[Game],
    config: ReportConfig,
    warnings: list[str],
) -> tuple[GeneratorFitReport | None, tuple[float, float]]:
    boards: list[ObservedBoard] = []
    for game in games:
        try:
            boards.append(ObservedBoard.from_game(game))
        except ValueError as exc:
            warnings.append(f"skipped a board during generator fitting: {exc}")
    if not boards:
        warnings.append("no boards with bomb cells; generator fitting was skipped")
        return None, _DEFAULT_MINE_PRIOR
    try:
        report = compare_generator_hypotheses(
            boards,
            simulations_per_hypothesis=config.generator_simulations,
            seed=config.seed,
            era=config.generator_era,
        )
    except Exception as exc:  # a report must still be produced
        warnings.append(f"generator fitting failed: {exc}")
        return None, laplace_mine_prior(boards)
    warnings.extend(report.warnings)
    return report, laplace_mine_prior(boards)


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


def _simulation_section(
    reward_config: RewardPayoutConfig | None,
    mine_prior: tuple[float, float],
    generator_report: GeneratorFitReport | None,
    config: ReportConfig,
    warnings: list[str],
) -> list[SimulatedProfitability]:
    if reward_config is None:
        warnings.append("no fitted reward config; simulated strategy comparison was skipped")
        return []
    if config.generator_hypothesis is not None:
        hypothesis = config.generator_hypothesis
    elif generator_report is not None and generator_report.selected_hypothesis is not None:
        hypothesis = generator_report.selected_hypothesis
        warnings.append(
            f"simulation uses selected hypothesis {hypothesis.value}; generator summary "
            "residuals remain"
        )
    elif generator_report is not None and generator_report.best_hypothesis is not None:
        hypothesis = generator_report.best_hypothesis
        warnings.append(
            f"simulation uses best-fitting hypothesis {hypothesis.value}; generator evidence "
            "may be inconclusive"
        )
    else:
        hypothesis = GeneratorHypothesis.H1
        warnings.append(
            "simulation uses default hypothesis H1 because no generator fit was available"
        )
    generator = GeneratorConfig(
        hypothesis=hypothesis,
        mine_prior=mine_prior,
    )
    if config.bet is None:
        raise ValueError("build_report must resolve the bet before simulating")
    simulations: list[SimulatedProfitability] = []
    for strategy in _strategy_list():
        try:
            simulations.append(
                simulate_profitability(
                    generator,
                    strategy,
                    reward_config,
                    ProfitabilityConfig(
                        bet=config.bet,
                        games_per_hour=config.games_per_hour,
                        simulations=config.simulations,
                        seed=config.seed,
                    ),
                )
            )
        except Exception as exc:  # one failing strategy must not abort the report
            warnings.append(f"simulation failed for {strategy.name}: {exc}")
    return simulations


def _net_chart(ctx: _ReportContext, out_dir: Path) -> Path | None:
    nets = [game.net for game in ctx.dataset.games if game.payout_known and game.net is not None]
    if not nets:
        ctx.warnings.append("no payout-known net values; net histogram was skipped")
        return None
    path = out_dir / "net_distribution.png"
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist([float(net) for net in nets], bins=12, color="#3a7ca5")
    axis.set_title("Observed net per game")
    axis.set_xlabel("Net")
    axis.set_ylabel("Games")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def _end_reason_chart(ctx: _ReportContext, out_dir: Path) -> Path | None:
    counts = ctx.dataset.end_reason_counts
    if sum(counts.values()) == 0:
        ctx.warnings.append("no games; end-reason chart was skipped")
        return None
    path = out_dir / "end_reasons.png"
    figure, axis = plt.subplots(figsize=(7, 4))
    labels = [reason.value for reason in counts]
    axis.bar(labels, list(counts.values()), color="#c47f3a")
    axis.set_title("End-reason counts")
    axis.set_ylabel("Games")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def _payout_chart_pairs(
    dataset: FeatureDataset,
    candidate: PayoutCandidate,
) -> list[tuple[float, float]]:
    """Return observed/predicted pairs for cash-out and perfect-clear rows only."""
    return [
        (float(game.payout), float(predict_payout(candidate, game)))
        for game in dataset.games
        if game.payout_known
        and game.end_reason is not GameEndReason.BOMB
        and game.payout is not None
    ]


def _payout_chart(ctx: _ReportContext, out_dir: Path) -> Path | None:
    best = _best_candidate(ctx.payout)
    if best is None:
        ctx.warnings.append("no payout model; payout-fit chart was skipped")
        return None
    pairs = _payout_chart_pairs(ctx.dataset, best)
    if not pairs:
        ctx.warnings.append("no payout values; payout-fit chart was skipped")
        return None
    observed_values = [pair[0] for pair in pairs]
    predicted_values = [pair[1] for pair in pairs]
    path = out_dir / "payout_fit.png"
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.scatter(observed_values, predicted_values, color="#2f6f4e", s=24)
    low = min(observed_values + predicted_values)
    high = max(observed_values + predicted_values)
    axis.plot([low, high], [low, high], color="#888888", linestyle="--")
    axis.set_title(f"OLS diagnostic: observed vs predicted payout ({best.name})")
    axis.set_xlabel("Observed payout")
    axis.set_ylabel("Predicted payout")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def _strategy_chart(ctx: _ReportContext, out_dir: Path) -> Path | None:
    if not ctx.simulations:
        ctx.warnings.append("no simulated strategies; strategy chart was skipped")
        return None
    names = [simulation.summary.strategy_name for simulation in ctx.simulations]
    values = [float(simulation.net_per_hour) for simulation in ctx.simulations]
    path = out_dir / "strategy_net_per_hour.png"
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.bar(range(len(values)), values, color="#7a5195")
    axis.set_xticks(range(len(values)), names, rotation=20, ha="right")
    axis.set_title("Simulated net per hour by strategy")
    axis.set_ylabel("Net per hour")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def _chart_paths(ctx: _ReportContext, out_dir: Path) -> list[Path]:
    charts = [
        chart
        for chart in (
            _net_chart(ctx, out_dir),
            _end_reason_chart(ctx, out_dir),
            _payout_chart(ctx, out_dir),
            _strategy_chart(ctx, out_dir),
        )
        if chart is not None
    ]
    return charts


def _section_dataset(ctx: _ReportContext) -> str:
    bets = [game.bet for game in ctx.games]
    known = sum(game.payout_known for game in ctx.dataset.games)
    lines = [
        "## Dataset",
        "",
        f"- Games: {len(ctx.dataset.games)}",
        f"- Payout-known games: {known}",
        f"- Dataset fingerprint: `{ctx.fingerprint}`",
        f"- Bet range: {min(bets) if bets else 'n/a'} to {max(bets) if bets else 'n/a'}",
        "",
        "| End reason | Games |",
        "|---|---:|",
    ]
    for reason, count in ctx.dataset.end_reason_counts.items():
        lines.append(f"| {reason.value} | {count} |")
    return "\n".join(lines)


def _diamond_comparison_lines(comparison: DiamondComparison) -> list[str]:
    """Render the constrained-versus-unconstrained diamond diagnostic as a table."""
    unconstrained = (
        "n/a"
        if comparison.unconstrained_multiplier is None
        else (f"{comparison.unconstrained_multiplier:.4f}")
    )
    if (
        comparison.unconstrained_ratio_ci_low is not None
        and comparison.unconstrained_ratio_ci_high is not None
    ):
        unconstrained += (
            f" (bootstrap 95% CI {comparison.unconstrained_ratio_ci_low:.3f} to "
            f"{comparison.unconstrained_ratio_ci_high:.3f})"
        )
    return [
        "### Diamond multiplier comparison",
        "",
        "| Model | Multiplier | R-squared | RMSE | Preferred |",
        "|---|---:|---:|---:|---:|",
        f"| constrained | {comparison.constrained_multiplier:.4f} | "
        f"{_format_optional(comparison.constrained_r_squared)} | "
        f"{_format_optional(comparison.constrained_rmse)} | "
        f"{'yes' if comparison.preferred == 'constrained' else ''} |",
        f"| unconstrained | {unconstrained} | "
        f"{_format_optional(comparison.unconstrained_r_squared)} | "
        f"{_format_optional(comparison.unconstrained_rmse)} | "
        f"{'yes' if comparison.preferred == 'unconstrained' else ''} |",
    ]


def _mine_nine_lines(comparison: MineNineComparison) -> list[str]:
    """Render the mixed-mode nine-mine coefficient diagnostic."""
    if comparison.ci_low is None or comparison.ci_high is None:
        interval = "n/a"
    else:
        interval = f"{comparison.ci_low:.4f} to {comparison.ci_high:.4f}"
    return [
        "### Nine-mine coefficient diagnostic",
        "",
        "| Term | Coefficient | Robust 95% CI | Supported | RMSE with term | RMSE without |",
        "|---|---:|---:|---|---:|---:|",
        f"| mine9_bonus | {comparison.coefficient:.6f} | {interval} | "
        f"{'yes' if comparison.supported else 'no'} | "
        f"{_format_optional(comparison.full_rmse, 2)} | "
        f"{_format_optional(comparison.nested_rmse, 2)} |",
    ]


def _format_optional(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _diamond_probability_audit_lines(ctx: _ReportContext) -> list[str]:
    """Show the unconditional safe-cell rate beside the opened-cell audit rate."""
    all_diamonds, all_cells = all_safe_reward_counts(ctx.games)
    opened_cells = sum(game.opened_safe for game in ctx.dataset.games)
    opened_diamonds = sum(game.diamonds for game in ctx.dataset.games)
    lines = ["Diamond-probability audit:"]
    if all_cells:
        lines.append(
            f"- all safe cells: {all_diamonds}/{all_cells} = {all_diamonds / all_cells:.6f}"
        )
    else:
        lines.append("- all safe cells: n/a")
    if opened_cells:
        lines.append(
            f"- opened cells (secondary): {opened_diamonds}/{opened_cells} = "
            f"{opened_diamonds / opened_cells:.6f}"
        )
    else:
        lines.append("- opened cells (secondary): n/a")
    return lines


def _section_payout(ctx: _ReportContext) -> str:
    best = _best_candidate(ctx.payout)
    lines = [
        "## Payout model",
        "",
        "### Reward config (used for simulation)",
        "",
    ]
    if ctx.reward.config is None:
        lines.append("No reward config could be fitted.")
    else:
        config = ctx.reward.config
        mine_term = (
            " + mine9_bonus * [mine_count == 9]"
            if ctx.reward.feature_mode in (RewardFeatureMode.LEGACY, RewardFeatureMode.MIXED)
            else ""
        )
        lines.extend(
            [
                f"- Feature mode: `{ctx.reward.feature_mode.value}`",
                f"- Fit observations: {ctx.reward.n_obs}",
                f"- RMSE (payout space): {ctx.reward.rmse}",
                f"- MAE (payout space): {ctx.reward.mae}",
                f"- R-squared: {ctx.reward.r_squared}",
                "",
                f"Per-bet model: `payout / bet ~ base + bag_fraction * (bags + "
                f"{config.diamond_multiplier} * diamonds) + perfect_bonus * perfect_clear"
                f"{mine_term}`",
                "",
                "| Parameter | Value |",
                "|---|---:|",
                f"| base_fixed | {config.base_fixed} |",
                f"| base_bet_fraction | {config.base_bet_fraction} |",
                f"| bag_fixed | {config.bag_fixed} |",
                f"| bag_bet_fraction | {config.bag_bet_fraction} |",
                f"| diamond_multiplier | {config.diamond_multiplier} |",
                f"| diamond_probability | {config.diamond_probability} |",
                f"| perfect_clear_bonus_fixed | {config.perfect_clear_bonus_fixed} |",
                f"| perfect_clear_bonus_bet_fraction | {config.perfect_clear_bonus_bet_fraction} |",
                f"| mine_count_9_bonus_fixed | {config.mine_count_9_bonus_fixed} |",
                f"| mine_count_9_bonus_bet_fraction | {config.mine_count_9_bonus_bet_fraction} |",
            ]
        )
        lines.extend(["", *_diamond_probability_audit_lines(ctx)])
        if ctx.reward.mine_nine is not None:
            lines.extend(["", *_mine_nine_lines(ctx.reward.mine_nine)])
        if ctx.reward.diamond_comparison is not None:
            lines.extend(["", *_diamond_comparison_lines(ctx.reward.diamond_comparison)])
        if ctx.reward.warnings:
            lines.extend(["", "Reward-fit warnings: " + "; ".join(ctx.reward.warnings)])

    lines.extend(
        [
            "",
            "### OLS diagnostics (exploratory)",
            "",
            "These regressions are diagnostics only and may be misspecified. The fitted reward "
            "config above is the model used for simulation.",
            "",
        ]
    )
    if not ctx.payout.candidates:
        lines.append("No OLS candidate could be fitted.")
        return "\n".join(lines)

    if best is not None:
        lines.append(f"Best OLS diagnostic: `{best.name}`")
    lines.extend(
        [
            "",
            "| Candidate | Formula | N | R-squared | Diamond premium | Warnings |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for candidate in ctx.payout.candidates:
        warning_text = "; ".join(candidate.warnings) if candidate.warnings else ""
        lines.append(
            f"| {candidate.name} | `{candidate.formula}` | {candidate.n_obs} | "
            f"{candidate.r_squared:.4f} | {candidate.diamond_premium} | {warning_text} |"
        )
    if best is not None:
        lines.extend(
            [
                "",
                f"Coefficients for the best OLS diagnostic (`{best.name}`):",
                "",
                "| Coefficient | Value |",
                "|---|---:|",
                f"| intercept | {best.intercept:.6f} |",
            ]
        )
        for name, value in sorted(best.coefficients.items()):
            lines.append(f"| {name} | {value:.6f} |")
        if best.premium_details:
            lines.append("")
            lines.append(
                "Premium details: "
                + ", ".join(
                    f"{name}={value:.6f}" for name, value in sorted(best.premium_details.items())
                )
            )
    return "\n".join(lines)


def _section_generator(ctx: _ReportContext) -> str:
    lines = ["## Generator hypotheses", ""]
    if ctx.generator is None:
        lines.append("Not enough boards with bomb cells were available for generator fitting.")
        return "\n".join(lines)
    selected = ctx.generator.selected_hypothesis or ctx.generator.best_hypothesis
    selection_reason = ctx.generator.selection_reason
    lines.extend(
        [
            f"Selected hypothesis: `{selected}`",
            "",
            f"- Era: `{ctx.generator.era}`",
            f"- Soft mine-edge lambda (H8): {ctx.generator.soft_mine_edge_lambda}",
            f"- Observed safe-cell disconnection rate: "
            f"{ctx.generator.observed_summary.safe_disconnected_rate:.4f}",
            "",
            f"Selection: {selection_reason}",
            "",
            f"Closest summary fit: `{ctx.generator.best_hypothesis}`",
            "",
            f"Conclusion: {ctx.generator.conclusion}",
            "",
            "| Hypothesis | Distance | Posterior predictive p | Role |",
            "|---|---:|---:|---|",
        ]
    )
    for candidate in ctx.generator.candidates:
        roles: list[str] = []
        if candidate.hypothesis is selected:
            roles.append("Selected")
        if candidate.hypothesis is ctx.generator.best_hypothesis:
            roles.append("Closest summary")
        lines.append(
            f"| {candidate.hypothesis.value} | {candidate.distance:.6f} | "
            f"{candidate.posterior_predictive_p:.4f} | {', '.join(roles)} |"
        )
    return "\n".join(lines)


def _section_profitability(ctx: _ReportContext) -> str:
    lines = ["## Profitability", ""]
    if ctx.observed is None:
        lines.append("Observed profitability is unavailable because no payouts are known.")
    else:
        observed = ctx.observed
        lines.extend(
            [
                "### Observed",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Games | {observed.games} |",
                f"| Mean net | {observed.mean_net} |",
                f"| Median net | {observed.median_net} |",
                f"| Standard error | {observed.stderr} |",
                f"| 95% CI | {observed.ci_low} to {observed.ci_high} |",
                f"| Mean payout | {observed.mean_payout} |",
                f"| Net per hour | {observed.net_per_hour} |",
            ]
        )
    if ctx.simulations:
        lines.extend(
            [
                "",
                "### Simulated strategies",
                "",
                "| Strategy | Mean net | 95% CI | Net/hour | Bomb rate | Cash-out rate | "
                "Perfect-clear rate |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for simulation in ctx.simulations:
            summary = simulation.summary
            lines.append(
                f"| {summary.strategy_name} | {summary.mean_net} | "
                f"{summary.ci_low} to {summary.ci_high} | {simulation.net_per_hour} | "
                f"{summary.bomb_rate:.3f} | {summary.cash_out_rate:.3f} | "
                f"{summary.perfect_clear_rate:.3f} |"
            )
    else:
        lines.extend(["", "No simulated strategies are available."])
    return "\n".join(lines)


def _markdown(ctx: _ReportContext, chart_paths: Sequence[Path]) -> str:
    best = _best_candidate(ctx.payout)
    observed_net_hour = None if ctx.observed is None else ctx.observed.net_per_hour
    lines = [
        f"# {ctx.config.title}",
        "",
        f"- Package version: {__version__}",
        f"- Seed: {ctx.config.seed}",
        f"- Games per hour: {ctx.config.games_per_hour}",
        f"- Bet: {ctx.config.bet}",
        f"- Payout feature mode: `{ctx.config.payout_mode.value}`",
        "",
        "## Executive summary",
        "",
        f"This report analyzes {len(ctx.dataset.games)} games. "
        + (
            "Reward config: fitted"
            + (
                f" (R-squared {ctx.reward.r_squared:.4f})"
                if ctx.reward.r_squared is not None
                else ""
            )
            + ". "
            if ctx.reward.config is not None
            else "Reward config: not fitted. "
        )
        + f"Best OLS diagnostic: {best.name if best is not None else 'none'}. "
        + (
            f"Observed net per hour: {observed_net_hour}."
            if observed_net_hour is not None
            else "Observed net per hour: n/a."
        ),
        "",
        _section_dataset(ctx),
        "",
        _section_payout(ctx),
        "",
        _section_generator(ctx),
        "",
        _section_profitability(ctx),
        "",
        "## Assumptions and caveats",
        "",
        "- Results are estimates from the loaded dataset, not guarantees.",
        "- Payout semantics must match the observed text; unknown payouts are excluded.",
        "- Simulated results depend on the fitted reward config and generator hypothesis.",
    ]
    for simulation in ctx.simulations:
        lines.extend(f"- {assumption}" for assumption in simulation.assumptions)
    if ctx.warnings:
        lines.extend(["", "Warnings:", ""])
        lines.extend(f"- {warning}" for warning in ctx.warnings)
    if chart_paths:
        lines.extend(["", "## Charts", ""])
        lines.extend(f"- {path.name}" for path in chart_paths)
    return "\n".join(lines) + "\n"


def build_report(games: Sequence[Game], config: ReportConfig) -> ReportResult:
    """Build a Markdown report, charts, and manifest, degrading gracefully on missing data."""
    out_dir = config.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    dataset = FeatureDataset.from_games(games)
    fingerprint = dataset_fingerprint(games)

    effective_config = config
    if config.bet is None:
        resolved_bet = _resolve_bet(dataset)
        effective_config = config.model_copy(update={"bet": resolved_bet})
        warnings.append(f"bet not provided; using observed modal bet {resolved_bet}")

    payout_report = fit_payout_models(dataset)
    warnings.extend(payout_report.warnings)
    diamond_probability = (
        all_safe_diamond_probability(games)
        if config.payout_mode in (RewardFeatureMode.ALL8, RewardFeatureMode.MIXED)
        else None
    )
    reward_fit = fit_reward_config(
        dataset,
        feature_mode=config.payout_mode,
        diamond_probability=diamond_probability,
    )
    warnings.extend(reward_fit.warnings)

    observed: ObservedProfitability | None = None
    if any(game.payout_known for game in dataset.games):
        try:
            observed = compute_observed_profitability(
                dataset,
                games_per_hour=effective_config.games_per_hour,
                seed=effective_config.seed,
            )
        except Exception as exc:
            warnings.append(f"observed profitability failed: {exc}")
    else:
        warnings.append("no payout-known games; observed profitability was skipped")

    generator_report, mine_prior = _generator_section(games, effective_config, warnings)
    simulations = _simulation_section(
        reward_fit.config,
        mine_prior,
        generator_report,
        effective_config,
        warnings,
    )

    context = _ReportContext(
        games=games,
        dataset=dataset,
        fingerprint=fingerprint,
        config=effective_config,
        payout=payout_report,
        reward=reward_fit,
        observed=observed,
        generator=generator_report,
        mine_prior=mine_prior,
        simulations=simulations,
        warnings=warnings,
    )
    chart_paths = _chart_paths(context, out_dir)
    markdown_path = out_dir / "report.md"
    markdown_path.write_text(_markdown(context, chart_paths), encoding="utf-8")

    manifest_path = out_dir / "manifest.json"
    generated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    manifest = {
        "version": __version__,
        "generated_at": generated_at,
        "dataset_fingerprint": fingerprint,
        "config": effective_config.model_dump(mode="json"),
        "seed": effective_config.seed,
        "warnings": warnings,
        "files": [str(path) for path in [markdown_path, *chart_paths]],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return ReportResult(
        out_dir=out_dir,
        markdown_path=markdown_path,
        chart_paths=chart_paths,
        manifest_path=manifest_path,
        warnings=warnings,
    )


__all__ = [
    "ReportConfig",
    "ReportResult",
    "build_report",
]
