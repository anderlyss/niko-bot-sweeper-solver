"""Typer command-line entry point."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, NoReturn

import typer
from rich.console import Console
from rich.table import Table

from niko_sweeper import __version__
from niko_sweeper.domain.board import BOARD_COLS, BOARD_ROWS, Board, CellCoord
from niko_sweeper.domain.enums import CellState
from niko_sweeper.domain.game import Game
from niko_sweeper.simulator.belief import DEFAULT_H8_EDGE_LAMBDA, DEFAULT_H8_MINE_PRIOR
from niko_sweeper.simulator.types import GeneratorHypothesis
from niko_sweeper.solver import SolveBudgetExceededError, SolveRequest, SolverError
from niko_sweeper.solver import solve as solve_board

if TYPE_CHECKING:
    from niko_sweeper.ingest.config import IngestConfig
    from niko_sweeper.ingest.persistence import PersistResult

app = typer.Typer(no_args_is_help=True, help="Niko Sweeper Solver command-line tools.")
ingest_app = typer.Typer(no_args_is_help=True, help="Decode, parse, and store recorded rounds.")
console = Console()
error_console = Console(stderr=True)

JsonlOption = Annotated[
    Path | None,
    typer.Option("--jsonl", help="JSONL file containing one game per line.", dir_okay=False),
]
DbOption = Annotated[
    Path | None,
    typer.Option("--db", help="SQLite database file produced by storage.", dir_okay=False),
]
_DEFAULT_H8_MINE_PRIOR_OPTION = ",".join(repr(value) for value in DEFAULT_H8_MINE_PRIOR)


def _fail(message: str) -> NoReturn:
    error_console.print(f"[red]Error:[/red] {message}")
    raise typer.Exit(code=1)


def _load_or_exit(jsonl: Path | None, db: Path | None) -> list[Game]:
    from niko_sweeper.analytics.dataset import load_games  # noqa: PLC0415

    try:
        return load_games(jsonl, db)
    except (OSError, ValueError) as exc:
        _fail(str(exc))


@app.command()
def version() -> None:
    """Print the application version."""
    typer.echo(__version__)


@app.command()
def analyze(  # noqa: PLR0915 - CLI prints several tables
    jsonl: JsonlOption = None,
    db: DbOption = None,
    games_per_hour: Annotated[
        int, typer.Option("--games-per-hour", min=1, help="Games played per hour.")
    ] = 20,
    payout_mode: Annotated[
        Literal["legacy", "all8", "mixed"],
        typer.Option(
            "--payout-mode",
            help=(
                "Reward feature mode: 'legacy' (nine-mine term, constrained 1.18 diamond), "
                "'all8' (eight-mine data, estimated diamond multiplier), or 'mixed' (mixed 8/9 "
                "data with an estimated, support-gated nine-mine term)."
            ),
        ),
    ] = "legacy",
) -> None:
    """Summarize a dataset, payout fit, and observed profitability."""
    from niko_sweeper.analytics.features import (  # noqa: PLC0415
        FeatureDataset,
        all_safe_diamond_probability,
    )
    from niko_sweeper.analytics.payout import fit_payout_models  # noqa: PLC0415
    from niko_sweeper.analytics.profitability import (  # noqa: PLC0415
        RewardFeatureMode,
        compute_observed_profitability,
        fit_reward_config,
    )

    games = _load_or_exit(jsonl, db)
    dataset = FeatureDataset.from_games(games)

    overview = Table(title="Dataset")
    overview.add_column("Metric")
    overview.add_column("Value", justify="right")
    overview.add_row("Games", str(len(games)))
    overview.add_row("Payout-known", str(sum(game.payout_known for game in dataset.games)))
    bets = [game.bet for game in dataset.games]
    overview.add_row("Bet min", str(min(bets)) if bets else "n/a")
    overview.add_row("Bet max", str(max(bets)) if bets else "n/a")
    console.print(overview)

    reasons = Table(title="End reasons")
    reasons.add_column("Reason")
    reasons.add_column("Games", justify="right")
    for reason, count in dataset.end_reason_counts.items():
        reasons.add_row(reason.value, str(count))
    console.print(reasons)

    payout = fit_payout_models(dataset)
    payout_table = Table(title="Payout fit")
    payout_table.add_column("Field")
    payout_table.add_column("Value", justify="right")
    payout_table.add_row("Best model", payout.best_model or "none")
    best = None
    if payout.best_model is not None:
        best = next(
            candidate for candidate in payout.candidates if candidate.name == payout.best_model
        )
        payout_table.add_row("R-squared", f"{best.r_squared:.4f}")
        payout_table.add_row("Diamond premium", str(best.diamond_premium))
    console.print(payout_table)
    for warning in payout.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")

    mode = RewardFeatureMode(payout_mode)
    diamond_probability = (
        all_safe_diamond_probability(games)
        if mode in (RewardFeatureMode.ALL8, RewardFeatureMode.MIXED)
        else None
    )
    reward = fit_reward_config(
        dataset,
        feature_mode=mode,
        diamond_probability=diamond_probability,
    )
    reward_table = Table(title=f"Reward config ({mode.value})")
    reward_table.add_column("Field")
    reward_table.add_column("Value", justify="right")
    reward_table.add_row("Fit observations", str(reward.n_obs))
    if reward.config is None:
        reward_table.add_row("Config", "not fitted")
    else:
        config = reward.config
        reward_table.add_row("base_bet_fraction", str(config.base_bet_fraction))
        reward_table.add_row("bag_bet_fraction", str(config.bag_bet_fraction))
        reward_table.add_row("diamond_multiplier", str(config.diamond_multiplier))
        reward_table.add_row("diamond_probability", f"{config.diamond_probability:.6f}")
        reward_table.add_row(
            "perfect_clear_bonus_bet_fraction",
            str(config.perfect_clear_bonus_bet_fraction),
        )
        reward_table.add_row(
            "mine_count_9_bonus_bet_fraction",
            str(config.mine_count_9_bonus_bet_fraction),
        )
        reward_table.add_row("R-squared", str(reward.r_squared))
        reward_table.add_row("RMSE (payout space)", str(reward.rmse))
        if reward.mine_nine is not None:
            mine_nine = reward.mine_nine
            interval = (
                "n/a"
                if mine_nine.ci_low is None or mine_nine.ci_high is None
                else f"{mine_nine.ci_low:.4f} to {mine_nine.ci_high:.4f}"
            )
            reward_table.add_row("mine9 coefficient", f"{mine_nine.coefficient:.6f}")
            reward_table.add_row("mine9 robust 95% CI", interval)
            reward_table.add_row("mine9 supported", str(mine_nine.supported))
            reward_table.add_row(
                "mine9 RMSE with/without",
                f"{mine_nine.full_rmse} / {mine_nine.nested_rmse}",
            )
    console.print(reward_table)
    for warning in reward.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")

    if any(game.payout_known for game in dataset.games):
        observed = compute_observed_profitability(
            dataset,
            games_per_hour=games_per_hour,
            seed=0,
        )
        observed_table = Table(title="Observed profitability")
        observed_table.add_column("Metric")
        observed_table.add_column("Value", justify="right")
        observed_table.add_row("Games", str(observed.games))
        observed_table.add_row("Mean net", str(observed.mean_net))
        observed_table.add_row("Median net", str(observed.median_net))
        observed_table.add_row("95% CI", f"{observed.ci_low} to {observed.ci_high}")
        observed_table.add_row("Mean payout", str(observed.mean_payout))
        observed_table.add_row("Net per hour", str(observed.net_per_hour))
        console.print(observed_table)
    else:
        console.print("Observed profitability unavailable: no payout-known games.")


@app.command()
def report(  # noqa: PLR0913, PLR0917 - CLI options are the public interface
    jsonl: JsonlOption = None,
    db: DbOption = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for report files.", dir_okay=True),
    ] = Path("data/reports/latest"),
    bet: Annotated[
        Decimal | None,
        typer.Option("--bet", help="Fixed bet used in simulation; default: observed modal bet."),
    ] = None,
    games_per_hour: Annotated[int, typer.Option("--games-per-hour", min=1)] = 20,
    simulations: Annotated[
        int, typer.Option("--simulations", min=1, help="Monte Carlo games per strategy.")
    ] = 500,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 0,
    generator_hypothesis: Annotated[
        GeneratorHypothesis | None,
        typer.Option(
            "--generator-hypothesis",
            help=(
                "Generator hypothesis to simulate; default: selected hypothesis (era-aware), "
                "else best fitted hypothesis, else H1."
            ),
        ),
    ] = None,
    generator_era: Annotated[
        Literal["legacy", "new"],
        typer.Option(
            "--generator-era",
            help=(
                "Generator era: 'legacy' (H1-H6, default) or 'new' (H1-H8, selects H7/H8). "
                "Use 'new' for 2026-12-07-era all-8 boards."
            ),
        ),
    ] = "legacy",
    payout_mode: Annotated[
        Literal["legacy", "all8", "mixed"],
        typer.Option(
            "--payout-mode",
            help=(
                "Reward feature mode: 'legacy' (nine-mine term, constrained 1.18 diamond), "
                "'all8' (eight-mine data, estimated diamond multiplier), or 'mixed' (mixed 8/9 "
                "data with an estimated, support-gated nine-mine term)."
            ),
        ),
    ] = "legacy",
) -> None:
    """Write a reproducible Markdown report, charts, and manifest."""
    from niko_sweeper.analytics.profitability import RewardFeatureMode  # noqa: PLC0415
    from niko_sweeper.analytics.report import (  # noqa: PLC0415
        ReportConfig,
        build_report,
    )

    games = _load_or_exit(jsonl, db)
    try:
        config = ReportConfig(
            out_dir=out,
            bet=bet,
            games_per_hour=games_per_hour,
            simulations=simulations,
            seed=seed,
            generator_hypothesis=generator_hypothesis,
            generator_era=generator_era,
            payout_mode=RewardFeatureMode(payout_mode),
        )
        result = build_report(games, config)
    except (OSError, ValueError) as exc:
        _fail(str(exc))

    console.print("Report written:")
    console.print(f"- Markdown: {result.markdown_path}")
    console.print(f"- Manifest: {result.manifest_path}")
    for chart in result.chart_paths:
        console.print(f"- Chart: {chart}")
    for warning in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")


@app.command("generator-audit")
def generator_audit(  # noqa: PLR0913, PLR0917 - CLI options are the public interface
    jsonl: JsonlOption = None,
    db: DbOption = None,
    old_jsonl: Annotated[
        Path | None,
        typer.Option(
            "--old-jsonl",
            help="Historical mixed 8/9-mine JSONL; its 8-mine subset is the fair comparison.",
            dir_okay=False,
        ),
    ] = None,
    old9_jsonl: Annotated[
        Path | None,
        typer.Option(
            "--old9-jsonl",
            help="Historical all-9-mine corrected JSONL, checked as a separate era.",
            dir_okay=False,
        ),
    ] = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for results.json and report.md."),
    ] = Path("data/reports/generator_audit"),
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 0,
    simulations: Annotated[
        int, typer.Option("--simulations", min=1, help="Simulations per hypothesis (8-mine).")
    ] = 1000,
    legacy_simulations: Annotated[
        int,
        typer.Option("--legacy-simulations", min=1, help="Simulations per hypothesis (all-9 era)."),
    ] = 300,
    soft_mine_edge_lambda: Annotated[
        float,
        typer.Option("--soft-mine-edge-lambda", min=0.0, help="H8 soft mine-edge penalty."),
    ] = 0.48,
) -> None:
    """Audit the 2026-12-07 generator era and write results.json plus report.md."""
    import sys  # noqa: PLC0415

    from niko_sweeper.analytics.dataset import load_games_from_jsonl  # noqa: PLC0415
    from niko_sweeper.analytics.generator_audit import run_generator_audit  # noqa: PLC0415

    new_games = _load_or_exit(jsonl, db)
    legacy_games = None
    if old_jsonl is not None:
        try:
            legacy_games = load_games_from_jsonl(old_jsonl)
        except (OSError, ValueError) as exc:
            _fail(str(exc))
    legacy_9_games = None
    if old9_jsonl is not None:
        try:
            legacy_9_games = load_games_from_jsonl(old9_jsonl)
        except (OSError, ValueError) as exc:
            _fail(str(exc))

    try:
        result = run_generator_audit(
            new_games,
            new_source=str(jsonl or db),
            legacy_games=legacy_games,
            legacy_source=str(old_jsonl) if old_jsonl is not None else "",
            legacy_9_games=legacy_9_games,
            legacy_9_source=str(old9_jsonl) if old9_jsonl is not None else "",
            out_dir=out,
            command=" ".join(sys.argv),
            seed=seed,
            simulations=simulations,
            legacy_simulations=legacy_simulations,
            soft_mine_edge_lambda=soft_mine_edge_lambda,
        )
    except (OSError, ValueError) as exc:
        _fail(str(exc))

    console.print("Generator audit written:")
    console.print(f"- Results: {out / 'results.json'}")
    console.print(f"- Report: {out / 'report.md'}")
    console.print(f"- Selected model: {result.selected_model}")
    console.print(f"- H7 verdict: {result.h7_verdict}")
    for warning in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")


@app.command("first-click-tournament")
def first_click_tournament(  # noqa: PLR0913, PLR0915, PLR0917 - CLI options are the public interface
    jsonl: JsonlOption = None,
    db: DbOption = None,
    games: Annotated[
        int,
        typer.Option("--games", min=1, help="Games per symmetry orbit."),
    ] = 2000,
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, help="Worker processes; default: all CPU cores."),
    ] = None,
    shards: Annotated[
        int | None,
        typer.Option("--shards", min=1, help="Shards per orbit; default: worker count."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 20_261_201,
    bet: Annotated[
        Decimal | None,
        typer.Option("--bet", help="Fixed bet; default: observed modal bet."),
    ] = None,
    games_per_hour: Annotated[int, typer.Option("--games-per-hour", min=1)] = 20,
    mcmc_samples: Annotated[
        int,
        typer.Option("--mcmc-samples", min=1, help="H6 MCMC samples per decision."),
    ] = 200,
    mcmc_burn_in: Annotated[
        int,
        typer.Option("--mcmc-burn-in", min=0, help="H6 MCMC burn-in steps per chain."),
    ] = 200,
    out: Annotated[
        Path,
        typer.Option("--out", help="Directory for results.json and report.md."),
    ] = Path("data/reports/first_click_tournament"),
) -> None:
    """Compare symmetry-equivalent first-click starts under the H6-aware policy."""
    from niko_sweeper.analytics.features import FeatureDataset  # noqa: PLC0415
    from niko_sweeper.analytics.first_click import (  # noqa: PLC0415
        FirstClickTournamentConfig,
        default_workers,
        result_to_dict,
        result_to_markdown,
        run_first_click_tournament,
    )
    from niko_sweeper.analytics.generator_fitting import (  # noqa: PLC0415
        ObservedBoard,
        laplace_mine_prior,
    )
    from niko_sweeper.analytics.profitability import fit_reward_config  # noqa: PLC0415
    from niko_sweeper.analytics.report import _resolve_bet  # noqa: PLC0415
    from niko_sweeper.simulator.types import (  # noqa: PLC0415
        GeneratorConfig,
        GeneratorHypothesis,
    )

    loaded = _load_or_exit(jsonl, db)
    dataset = FeatureDataset.from_games(loaded)
    reward_fit = fit_reward_config(dataset)
    if reward_fit.config is None:
        _fail("could not fit a reward config; first-click tournament needs known payouts")
    reward_config = reward_fit.config
    resolved_bet = bet if bet is not None else _resolve_bet(dataset)
    boards: list[ObservedBoard] = []
    skipped_boards = 0
    for game in loaded:
        try:
            boards.append(ObservedBoard.from_game(game))
        except ValueError:
            skipped_boards += 1
    mine_prior = laplace_mine_prior(boards) if boards else (0.5, 0.5)
    generator = GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=mine_prior)
    resolved_workers = workers if workers is not None else default_workers()
    resolved_shards = shards if shards is not None else resolved_workers

    try:
        config = FirstClickTournamentConfig(
            games_per_orbit=games,
            seed=seed,
            workers=resolved_workers,
            shards=resolved_shards,
            mcmc_samples=mcmc_samples,
            mcmc_burn_in=mcmc_burn_in,
            games_per_hour=games_per_hour,
        )
        last_reported = 0

        def progress(completed: int, total: int) -> None:
            nonlocal last_reported
            interval = max(1, total // 8)
            if completed == total or completed - last_reported >= interval:
                last_reported = completed
                console.print(f"Progress {completed}/{total} chunks")

        result = run_first_click_tournament(
            generator,
            reward_config,
            resolved_bet,
            config,
            progress=progress,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        _fail(str(exc))

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(result_to_dict(result), indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(result_to_markdown(result), encoding="utf-8")

    console.print(
        f"Dataset {len(loaded)} games; bet {resolved_bet}; H6; mine prior "
        f"P(8)={mine_prior[0]:.4f}, P(9)={mine_prior[1]:.4f}; "
        f"{games} games/orbit; {resolved_workers} workers."
    )
    if skipped_boards:
        console.print(
            f"[yellow]Warning:[/yellow] {skipped_boards} games had no bomb cells and were "
            "skipped when deriving the mine prior."
        )
    for warning in reward_fit.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")

    classes = Table(title="First-click classes")
    classes.add_column("Class")
    classes.add_column("Mean net", justify="right")
    classes.add_column("95% CI", justify="right")
    classes.add_column("Net/hour", justify="right")
    for item in result.classes:
        classes.add_row(
            item.kind,
            f"{item.mean_net:,.2f}",
            f"{item.ci_low:,.2f} to {item.ci_high:,.2f}",
            f"{item.net_per_hour:,.2f}",
        )
    console.print(classes)

    comparisons = Table(title="Difference vs corner")
    comparisons.add_column("Class")
    comparisons.add_column("Difference", justify="right")
    comparisons.add_column("Descriptive 95% CI", justify="right")
    for comparison in result.comparisons:
        comparisons.add_row(
            comparison.kind,
            f"{comparison.mean_difference:,.2f}",
            f"{comparison.ci_low:,.2f} to {comparison.ci_high:,.2f}",
        )
    console.print(comparisons)
    console.print(f"Results: {out / 'results.json'}")
    console.print(f"Report: {out / 'report.md'}")


_POMCP_CLICK_PARTS = 2


@app.command("pomcp-pilot")
def pomcp_pilot(  # noqa: PLR0913, PLR0915, PLR0917 - CLI options are the public interface
    jsonl: JsonlOption = None,
    db: DbOption = None,
    boards: Annotated[
        int,
        typer.Option("--boards", min=1, help="Number of paired generated boards."),
    ] = 300,
    budgets: Annotated[
        str,
        typer.Option("--budgets", help="Comma-separated POMCP simulation budgets."),
    ] = "100,500,2000",
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, help="Worker processes; default: all CPU cores."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 20_261_201,
    bet: Annotated[
        Decimal | None,
        typer.Option("--bet", help="Fixed bet; default: observed modal bet."),
    ] = None,
    first_click: Annotated[
        str,
        typer.Option("--first-click", help="First click as COL,ROW; default: 1,0."),
    ] = "1,0",
    mcmc_samples: Annotated[
        int,
        typer.Option("--mcmc-samples", min=1, help="H6 MCMC samples per decision."),
    ] = 200,
    mcmc_burn_in: Annotated[
        int,
        typer.Option("--mcmc-burn-in", min=0, help="H6 MCMC burn-in steps per chain."),
    ] = 200,
    pomcp_worlds: Annotated[
        int,
        typer.Option("--pomcp-worlds", min=1, help="POMCP root particles."),
    ] = 200,
    pomcp_max_depth: Annotated[
        int,
        typer.Option("--pomcp-max-depth", min=1, help="POMCP tree depth cap."),
    ] = 16,
    pomcp_max_rollout_steps: Annotated[
        int,
        typer.Option("--pomcp-rollout-steps", min=1, help="POMCP rollout step cap."),
    ] = 16,
    pomcp_max_actions: Annotated[
        int | None,
        typer.Option(
            "--pomcp-max-actions",
            min=1,
            help="Optional root action cap by H6 probability; cash-out is added separately.",
        ),
    ] = 6,
    rollout: Annotated[
        str,
        typer.Option("--rollout", help="Rollout policy: cheap or h6_aware."),
    ] = "cheap",
    rollout_h6_samples: Annotated[
        int,
        typer.Option("--rollout-h6-samples", min=1, help="H6 rollout particles per decision."),
    ] = 20,
    rollout_h6_burn_in: Annotated[
        int,
        typer.Option("--rollout-h6-burn-in", min=0, help="H6 rollout burn-in."),
    ] = 20,
    out: Annotated[
        Path,
        typer.Option("--out", help="Directory for results.json and report.md."),
    ] = Path("data/reports/pomcp_pilot"),
) -> None:
    """Run a paired POMCP-vs-H6-aware pilot without Numba."""
    from niko_sweeper.analytics.features import FeatureDataset  # noqa: PLC0415
    from niko_sweeper.analytics.generator_fitting import (  # noqa: PLC0415
        ObservedBoard,
        laplace_mine_prior,
    )
    from niko_sweeper.analytics.pomcp_pilot import (  # noqa: PLC0415
        PomcpPilotConfig,
        default_workers,
        result_to_dict,
        result_to_markdown,
        run_paired_pilot,
    )
    from niko_sweeper.analytics.profitability import fit_reward_config  # noqa: PLC0415
    from niko_sweeper.analytics.report import _resolve_bet  # noqa: PLC0415
    from niko_sweeper.simulator.types import (  # noqa: PLC0415
        GeneratorConfig,
        GeneratorHypothesis,
    )

    try:
        parsed_budgets = tuple(int(part.strip()) for part in budgets.split(",") if part.strip())
    except ValueError:
        _fail("--budgets must be a comma-separated list of integers")
    if not parsed_budgets or any(value < 1 for value in parsed_budgets):
        _fail("--budgets must contain positive integers")
    try:
        click_parts = [int(part.strip()) for part in first_click.split(",")]
    except ValueError:
        _fail("--first-click must be COL,ROW")
    if len(click_parts) != _POMCP_CLICK_PARTS:
        _fail("--first-click must be COL,ROW")
    col, row = click_parts
    if not (0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS):
        _fail("--first-click must be inside the 4x7 board")
    click = CellCoord(col=col, row=row)

    loaded = _load_or_exit(jsonl, db)
    dataset = FeatureDataset.from_games(loaded)
    reward_fit = fit_reward_config(dataset)
    if reward_fit.config is None:
        _fail("could not fit a reward config; POMCP pilot needs known payouts")
    resolved_bet = bet if bet is not None else _resolve_bet(dataset)
    boards_for_prior: list[ObservedBoard] = []
    skipped_boards = 0
    for game in loaded:
        try:
            boards_for_prior.append(ObservedBoard.from_game(game))
        except ValueError:
            skipped_boards += 1
    mine_prior = laplace_mine_prior(boards_for_prior) if boards_for_prior else (0.5, 0.5)
    generator = GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=mine_prior)
    resolved_workers = workers if workers is not None else default_workers()

    try:
        config = PomcpPilotConfig(
            boards=boards,
            budgets=parsed_budgets,
            seed=seed,
            workers=resolved_workers,
            first_click=click,
            mcmc_samples=mcmc_samples,
            mcmc_burn_in=mcmc_burn_in,
            pomcp_worlds=pomcp_worlds,
            pomcp_max_depth=pomcp_max_depth,
            pomcp_max_rollout_steps=pomcp_max_rollout_steps,
            pomcp_max_actions=pomcp_max_actions,
            rollout=rollout,
            rollout_h6_samples=rollout_h6_samples,
            rollout_h6_burn_in=rollout_h6_burn_in,
        )
        last_reported = 0

        def progress(completed: int, total: int) -> None:
            nonlocal last_reported
            interval = max(1, total // 8)
            if completed == total or completed - last_reported >= interval:
                last_reported = completed
                console.print(f"Progress {completed}/{total} boards")

        result = run_paired_pilot(
            generator,
            reward_fit.config,
            resolved_bet,
            config,
            progress=progress,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        _fail(str(exc))

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(result_to_dict(result), indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(result_to_markdown(result), encoding="utf-8")

    console.print(
        f"Dataset {len(loaded)} games; bet {resolved_bet}; H6; mine prior "
        f"P(8)={mine_prior[0]:.4f}, P(9)={mine_prior[1]:.4f}; "
        f"{boards} boards; first click {click.col},{click.row}; {resolved_workers} workers."
    )
    if skipped_boards:
        console.print(
            f"[yellow]Warning:[/yellow] {skipped_boards} games had no bomb cells and were "
            "skipped when deriving the mine prior."
        )
    for warning in reward_fit.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")

    table = Table(title="POMCP paired pilot")
    table.add_column("Policy")
    table.add_column("Mean net", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("Paired Δ", justify="right")
    table.add_column("Δ 95% CI", justify="right")
    table.add_column("Improved")
    table.add_column("Mean s/round", justify="right")
    for policy in result.policies:
        table.add_row(
            policy.policy,
            f"{policy.mean_net:,.2f}",
            f"{policy.ci_low:,.2f} to {policy.ci_high:,.2f}",
            f"{policy.paired_mean_difference:,.2f}",
            f"{policy.paired_ci_low:,.2f} to {policy.paired_ci_high:,.2f}",
            f"{policy.improved_boards}/{policy.games}",
            f"{policy.mean_seconds:.3f}",
        )
    console.print(table)
    promising = [policy.policy for policy in result.policies if policy.promising]
    console.print(
        "Promising: "
        + (", ".join(promising) if promising else "none")
        + " (paired Δ >= 1,000/game and lower 95% CI > 0)."
    )
    console.print(f"Results: {out / 'results.json'}")
    console.print(f"Report: {out / 'report.md'}")


@app.command("h6-pilot")
def h6_pilot(  # noqa: PLR0913, PLR0915, PLR0917 - CLI options are the public interface
    jsonl: JsonlOption = None,
    db: DbOption = None,
    boards: Annotated[
        int,
        typer.Option("--boards", min=1, help="Number of paired generated boards."),
    ] = 300,
    variants: Annotated[
        str,
        typer.Option(
            "--variants",
            help="Comma-separated variants: h6_v2_200,h6_v2_1000,ev_200,ev_1000.",
        ),
    ] = "h6_v2_200,h6_v2_1000,ev_200,ev_1000",
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, help="Worker processes; default: all CPU cores."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 20_261_201,
    bet: Annotated[
        Decimal | None,
        typer.Option("--bet", help="Fixed bet; default: observed modal bet."),
    ] = None,
    first_click: Annotated[
        str,
        typer.Option("--first-click", help="First click as COL,ROW; default: 1,0."),
    ] = "1,0",
    burn_in: Annotated[
        int,
        typer.Option("--burn-in", min=0, help="MCMC burn-in per chain."),
    ] = 500,
    thinning: Annotated[
        int,
        typer.Option("--thinning", min=1, help="Keep every k-th post-burn-in state."),
    ] = 5,
    chains: Annotated[
        int,
        typer.Option("--chains", min=1, help="Independent MCMC chains per mine total."),
    ] = 4,
    out: Annotated[
        Path,
        typer.Option("--out", help="Directory for results.json and report.md."),
    ] = Path("data/reports/h6_pilot"),
) -> None:
    """Compare H6 sampler variants on the same paired boards."""
    from niko_sweeper.analytics.features import FeatureDataset  # noqa: PLC0415
    from niko_sweeper.analytics.generator_fitting import (  # noqa: PLC0415
        ObservedBoard,
        laplace_mine_prior,
    )
    from niko_sweeper.analytics.h6_pilot import (  # noqa: PLC0415
        H6PilotConfig,
        default_workers,
        result_to_dict,
        result_to_markdown,
        run_h6_pilot,
    )
    from niko_sweeper.analytics.profitability import fit_reward_config  # noqa: PLC0415
    from niko_sweeper.analytics.report import _resolve_bet  # noqa: PLC0415
    from niko_sweeper.simulator.types import (  # noqa: PLC0415
        GeneratorConfig,
        GeneratorHypothesis,
    )

    parsed_variants = tuple(part.strip() for part in variants.split(",") if part.strip())
    if not parsed_variants:
        _fail("--variants must contain at least one variant")
    try:
        click_parts = [int(part.strip()) for part in first_click.split(",")]
    except ValueError:
        _fail("--first-click must be COL,ROW")
    if len(click_parts) != _POMCP_CLICK_PARTS:
        _fail("--first-click must be COL,ROW")
    col, row = click_parts
    if not (0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS):
        _fail("--first-click must be inside the 4x7 board")
    click = CellCoord(col=col, row=row)

    loaded = _load_or_exit(jsonl, db)
    dataset = FeatureDataset.from_games(loaded)
    reward_fit = fit_reward_config(dataset)
    if reward_fit.config is None:
        _fail("could not fit a reward config; H6 pilot needs known payouts")
    resolved_bet = bet if bet is not None else _resolve_bet(dataset)
    boards_for_prior: list[ObservedBoard] = []
    skipped_boards = 0
    for game in loaded:
        try:
            boards_for_prior.append(ObservedBoard.from_game(game))
        except ValueError:
            skipped_boards += 1
    mine_prior = laplace_mine_prior(boards_for_prior) if boards_for_prior else (0.5, 0.5)
    generator = GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=mine_prior)
    resolved_workers = workers if workers is not None else default_workers()

    try:
        config = H6PilotConfig(
            boards=boards,
            variants=parsed_variants,
            seed=seed,
            workers=resolved_workers,
            first_click=click,
            mcmc_burn_in=burn_in,
            thinning=thinning,
            chains=chains,
        )
        last_reported = 0

        def progress(completed: int, total: int) -> None:
            nonlocal last_reported
            interval = max(1, total // 8)
            if completed == total or completed - last_reported >= interval:
                last_reported = completed
                console.print(f"Progress {completed}/{total} boards")

        result = run_h6_pilot(
            generator,
            reward_fit.config,
            resolved_bet,
            config,
            progress=progress,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        _fail(str(exc))

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(result_to_dict(result), indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(result_to_markdown(result), encoding="utf-8")

    console.print(
        f"Dataset {len(loaded)} games; bet {resolved_bet}; H6; mine prior "
        f"P(8)={mine_prior[0]:.4f}, P(9)={mine_prior[1]:.4f}; "
        f"{boards} boards; first click {click.col},{click.row}; {resolved_workers} workers."
    )
    if skipped_boards:
        console.print(
            f"[yellow]Warning:[/yellow] {skipped_boards} games had no bomb cells and were "
            "skipped when deriving the mine prior."
        )
    for warning in reward_fit.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")

    table = Table(title="H6 sampler pilot")
    table.add_column("Policy")
    table.add_column("Mean net", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("Paired Δ", justify="right")
    table.add_column("Δ 95% CI", justify="right")
    table.add_column("Improved")
    table.add_column("Bomb", justify="right")
    table.add_column("Cash", justify="right")
    table.add_column("Perfect", justify="right")
    table.add_column("Mean s/round", justify="right")
    for policy in result.policies:
        table.add_row(
            policy.policy,
            f"{policy.mean_net:,.2f}",
            f"{policy.ci_low:,.2f} to {policy.ci_high:,.2f}",
            f"{policy.paired_mean_difference:,.2f}",
            f"{policy.paired_ci_low:,.2f} to {policy.paired_ci_high:,.2f}",
            f"{policy.improved_boards}/{policy.games}",
            f"{policy.bomb_rate:.3f}",
            f"{policy.cash_out_rate:.3f}",
            f"{policy.perfect_clear_rate:.3f}",
            f"{policy.mean_seconds:.3f}",
        )
    console.print(table)
    console.print(f"Results: {out / 'results.json'}")
    console.print(f"Report: {out / 'report.md'}")


@app.command("h8-pilot")
def h8_pilot(  # noqa: PLR0913, PLR0915, PLR0917 - CLI options are the public interface
    boards: Annotated[
        int,
        typer.Option("--boards", min=1, help="Number of paired generated boards."),
    ] = 2_000,
    variants: Annotated[
        str,
        typer.Option(
            "--variants",
            help=("Comma-separated variants: h8_aware_200,h8_aware_1000,h8_ev_200,h8_ev_1000."),
        ),
    ] = "h8_aware_200,h8_aware_1000,h8_ev_200,h8_ev_1000",
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, help="Worker processes; default: all CPU cores."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 20_261_207,
    bet: Annotated[
        Decimal,
        typer.Option("--bet", help="Fixed bet; default: 30000."),
    ] = Decimal("30000"),
    first_click: Annotated[
        str,
        typer.Option("--first-click", help="First click as COL,ROW; default: 3,3."),
    ] = "3,3",
    burn_in: Annotated[
        int,
        typer.Option("--burn-in", min=0, help="MCMC burn-in per chain."),
    ] = 500,
    thinning: Annotated[
        int,
        typer.Option("--thinning", min=1, help="Keep every k-th post-burn-in state."),
    ] = 5,
    chains: Annotated[
        int,
        typer.Option("--chains", min=1, help="Independent MCMC chains."),
    ] = 4,
    games_per_hour: Annotated[
        int, typer.Option("--games-per-hour", min=1, help="Games played per hour.")
    ] = 20,
    soft_mine_edge_lambda: Annotated[
        float,
        typer.Option("--soft-mine-edge-lambda", min=0.0, help="H8 soft mine-edge penalty."),
    ] = 0.48,
    out: Annotated[
        Path,
        typer.Option("--out", help="Directory for results.json and report.md."),
    ] = Path("data/reports/strategy_h8_2026-12-07"),
) -> None:
    """Compare H8-aware and H8 EV strategies on the same paired all-8 boards."""
    from niko_sweeper.analytics.h8_pilot import (  # noqa: PLC0415
        H8PilotConfig,
        default_workers,
        result_to_dict,
        result_to_markdown,
        run_h8_pilot,
    )
    from niko_sweeper.analytics.new_era import (  # noqa: PLC0415
        NEW_ERA_ALL8_REWARD_CONFIG,
    )
    from niko_sweeper.simulator.types import (  # noqa: PLC0415
        GeneratorConfig,
        GeneratorHypothesis,
    )

    parsed_variants = tuple(part.strip() for part in variants.split(",") if part.strip())
    if not parsed_variants:
        _fail("--variants must contain at least one variant")
    try:
        click_parts = [int(part.strip()) for part in first_click.split(",")]
    except ValueError:
        _fail("--first-click must be COL,ROW")
    if len(click_parts) != _POMCP_CLICK_PARTS:
        _fail("--first-click must be COL,ROW")
    col, row = click_parts
    if not (0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS):
        _fail("--first-click must be inside the 4x7 board")
    click = CellCoord(col=col, row=row)

    generator = GeneratorConfig(
        hypothesis=GeneratorHypothesis.H8,
        mine_prior=(1.0, 0.0),
        soft_mine_edge_lambda=soft_mine_edge_lambda,
    )
    resolved_workers = workers if workers is not None else default_workers()
    try:
        config = H8PilotConfig(
            boards=boards,
            variants=parsed_variants,
            seed=seed,
            workers=resolved_workers,
            first_click=click,
            mcmc_burn_in=burn_in,
            thinning=thinning,
            chains=chains,
            games_per_hour=games_per_hour,
            soft_mine_edge_lambda=soft_mine_edge_lambda,
        )
        last_reported = 0

        def progress(completed: int, total: int) -> None:
            nonlocal last_reported
            interval = max(1, total // 8)
            if completed == total or completed - last_reported >= interval:
                last_reported = completed
                console.print(f"Progress {completed}/{total} boards")

        result = run_h8_pilot(
            generator,
            NEW_ERA_ALL8_REWARD_CONFIG,
            bet,
            config,
            progress=progress,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        _fail(str(exc))

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(result_to_dict(result), indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(result_to_markdown(result), encoding="utf-8")

    console.print(
        f"H8 benchmark: {boards} boards; bet {bet}; first click {click.col},{click.row}; "
        f"P(8)={generator.mine_prior[0]:.4f}; lambda_edges={soft_mine_edge_lambda}; "
        f"{resolved_workers} workers; {result.elapsed_s:.1f} s."
    )
    table = Table(title="H8-aware strategy benchmark")
    table.add_column("Policy")
    table.add_column("Particles", justify="right")
    table.add_column("Mean net", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("Net/hour", justify="right")
    table.add_column("Paired Δ", justify="right")
    table.add_column("Δ 95% CI", justify="right")
    table.add_column("Improved")
    table.add_column("Bomb", justify="right")
    table.add_column("Cash", justify="right")
    table.add_column("Perfect", justify="right")
    table.add_column("Mean s/round", justify="right")
    for policy in result.policies:
        table.add_row(
            policy.policy,
            str(policy.particles),
            f"{policy.mean_net:,.2f}",
            f"{policy.ci_low:,.2f} to {policy.ci_high:,.2f}",
            f"{policy.net_per_hour:,.2f}",
            f"{policy.paired_mean_difference:,.2f}",
            f"{policy.paired_ci_low:,.2f} to {policy.paired_ci_high:,.2f}",
            f"{policy.improved_boards}/{policy.games}",
            f"{policy.bomb_rate:.3f}",
            f"{policy.cash_out_rate:.3f}",
            f"{policy.perfect_clear_rate:.3f}",
            f"{policy.mean_seconds:.3f}",
        )
    console.print(table)
    console.print(f"Results: {out / 'results.json'}")
    console.print(f"Report: {out / 'report.md'}")


@app.command("first-click-h8-tournament")
def first_click_h8_tournament(  # noqa: PLR0913, PLR0917 - CLI options are the interface
    games: Annotated[
        int,
        typer.Option("--games", min=1, help="Screening games per cell per strategy."),
    ] = 300,
    finalist_games: Annotated[
        int,
        typer.Option("--finalist-games", min=1, help="Finalist games per cell per strategy."),
    ] = 2_000,
    finalists: Annotated[
        int,
        typer.Option("--finalists", min=1, max=28, help="Cells advanced to the full budget."),
    ] = 6,
    variants: Annotated[
        str,
        typer.Option("--variants", help="Exactly two comma-separated strategies."),
    ] = "h8_aware_200,h8_ev_200",
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, help="Worker processes; default: all CPU cores."),
    ] = None,
    shards: Annotated[
        int | None,
        typer.Option("--shards", min=1, help="Shards per cell; default: worker count."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 20_261_208,
    bet: Annotated[
        Decimal,
        typer.Option("--bet", help="Fixed bet; default: 30000."),
    ] = Decimal("30000"),
    burn_in: Annotated[
        int,
        typer.Option("--burn-in", min=0, help="MCMC burn-in per chain."),
    ] = 500,
    thinning: Annotated[
        int,
        typer.Option("--thinning", min=1, help="Keep every k-th post-burn-in state."),
    ] = 5,
    chains: Annotated[
        int,
        typer.Option("--chains", min=1, help="Independent MCMC chains."),
    ] = 4,
    games_per_hour: Annotated[
        int, typer.Option("--games-per-hour", min=1, help="Games played per hour.")
    ] = 20,
    mine_prior: Annotated[
        str,
        typer.Option(
            "--mine-prior",
            help="Mine-count prior as P8,P9. Default: mixed 2026-12-11 Laplace prior.",
        ),
    ] = _DEFAULT_H8_MINE_PRIOR_OPTION,
    payout_mode: Annotated[
        Literal["mixed", "all8"],
        typer.Option(
            "--payout-mode",
            help="Payout model: 'mixed' (current) or 'all8' (historical 2026-12-07/08).",
        ),
    ] = "mixed",
    soft_mine_edge_lambda: Annotated[
        float,
        typer.Option("--soft-mine-edge-lambda", min=0.0, help="H8 soft mine-edge penalty."),
    ] = DEFAULT_H8_EDGE_LAMBDA,
    out: Annotated[
        Path,
        typer.Option("--out", help="Directory for results.json and report.md."),
    ] = Path("data/reports/first_click_h8_2026-12-11"),
) -> None:
    """Tournament comparing all 28 first-click cells under the H8 generator."""
    from niko_sweeper.analytics.first_click_h8 import (  # noqa: PLC0415
        FirstClickH8Config,
        default_workers,
        result_to_dict,
        result_to_markdown,
        run_first_click_h8_tournament,
    )
    from niko_sweeper.analytics.new_era import (  # noqa: PLC0415
        NEW_ERA_ALL8_REWARD_CONFIG,
        NEW_ERA_MIXED_REWARD_CONFIG,
    )
    from niko_sweeper.simulator.types import (  # noqa: PLC0415
        GeneratorConfig,
        GeneratorHypothesis,
    )

    parsed_variants = tuple(part.strip() for part in variants.split(",") if part.strip())
    try:
        prior_parts = [float(part.strip()) for part in mine_prior.split(",")]
    except ValueError:
        _fail("--mine-prior must be P8,P9")
    if len(prior_parts) != len(DEFAULT_H8_MINE_PRIOR):
        _fail("--mine-prior must be P8,P9")
    parsed_prior = (prior_parts[0], prior_parts[1])
    reward_config = (
        NEW_ERA_MIXED_REWARD_CONFIG if payout_mode == "mixed" else NEW_ERA_ALL8_REWARD_CONFIG
    )
    generator = GeneratorConfig(
        hypothesis=GeneratorHypothesis.H8,
        mine_prior=parsed_prior,
        soft_mine_edge_lambda=soft_mine_edge_lambda,
    )
    resolved_workers = workers if workers is not None else default_workers()
    resolved_shards = shards if shards is not None else resolved_workers
    try:
        config = FirstClickH8Config(
            screening_games_per_cell=games,
            finalist_games_per_cell=finalist_games,
            finalist_count=finalists,
            strategies=parsed_variants,
            seed=seed,
            workers=resolved_workers,
            shards_per_cell=resolved_shards,
            mcmc_burn_in=burn_in,
            thinning=thinning,
            chains=chains,
            games_per_hour=games_per_hour,
            soft_mine_edge_lambda=soft_mine_edge_lambda,
        )
        last_reported = {"screening": 0, "finalist": 0}

        def progress(phase: str, completed: int, total: int) -> None:
            interval = max(1, total // 8)
            if completed == total or completed - last_reported[phase] >= interval:
                last_reported[phase] = completed
                console.print(f"Progress {phase} {completed}/{total} shards")

        result = run_first_click_h8_tournament(
            generator,
            reward_config,
            bet,
            config,
            progress=progress,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        _fail(str(exc))

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(result_to_dict(result), indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(result_to_markdown(result), encoding="utf-8")

    console.print(
        f"H8 first-click tournament: {games} screening games/cell and "
        f"{finalist_games} finalist games/cell; bet {bet}; "
        f"P(8)={generator.mine_prior[0]:.4f}, P(9)={generator.mine_prior[1]:.4f}; "
        f"payout={payout_mode}; lambda_edges={soft_mine_edge_lambda}; "
        f"{resolved_workers} workers; {result.total_elapsed_s:.1f} s."
    )
    table = Table(title="Selected finalists")
    table.add_column("Rank")
    table.add_column("Cell")
    table.add_column("Kind")
    table.add_column("Rank mean", justify="right")
    table.add_column("Worst mean", justify="right")
    for rank, cell in enumerate(result.finalists, start=1):
        table.add_row(
            str(rank),
            cell.name,
            cell.kind,
            f"{cell.ranking_mean:,.2f}",
            f"{cell.worst_strategy_mean:,.2f}",
        )
    console.print(table)
    console.print(f"Results: {out / 'results.json'}")
    console.print(f"Report: {out / 'report.md'}")


@app.command()
def strategy(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917 - CLI is the public interface
    jsonl: JsonlOption = None,
    db: DbOption = None,
    simulations: Annotated[
        int, typer.Option("--simulations", min=1, help="Monte Carlo games per policy.")
    ] = 500,
    oracle_games: Annotated[
        int, typer.Option("--oracle-games", min=1, help="Games for the full-information oracle.")
    ] = 2000,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 0,
    bet: Annotated[
        Decimal | None,
        typer.Option("--bet", help="Fixed bet; default: observed modal bet."),
    ] = None,
    h6_samples: Annotated[
        int,
        typer.Option(
            "--h6-samples",
            min=1,
            help="Stage 5.8A rejection particles per decision; used only with --no-mcmc.",
        ),
    ] = 50,
    mcmc_samples: Annotated[
        int,
        typer.Option("--mcmc-samples", min=1, help="H6 MCMC samples per decision."),
    ] = 200,
    mcmc_burn_in: Annotated[
        int,
        typer.Option("--mcmc-burn-in", min=0, help="H6 MCMC burn-in steps per chain."),
    ] = 200,
    no_mcmc: Annotated[
        bool,
        typer.Option("--no-mcmc", help="Reproduce Stage 5.8A with the rejection sampler."),
    ] = False,
    cash_out_value: Annotated[
        Decimal | None,
        typer.Option(
            "--cash-out-value",
            help="Optional cash_out_value/bet threshold row using the H6-aware policy.",
        ),
    ] = None,
    pimc: Annotated[
        bool,
        typer.Option(
            "--pimc",
            help="Add a PIMC/lookahead row over sampled H6 MCMC worlds.",
        ),
    ] = False,
    pimc_worlds: Annotated[
        int,
        typer.Option("--pimc-worlds", min=1, help="H6 MCMC worlds per PIMC decision."),
    ] = 8,
    pimc_actions: Annotated[
        int,
        typer.Option("--pimc-actions", min=1, help="Candidate clicks evaluated per PIMC decision."),
    ] = 5,
    pimc_max_steps: Annotated[
        int,
        typer.Option("--pimc-max-steps", min=1, help="Rollout step cap per PIMC world."),
    ] = 24,
    games_per_hour: Annotated[int, typer.Option("--games-per-hour", min=1)] = 20,
    payout_mode: Annotated[
        Literal["legacy", "all8", "mixed"],
        typer.Option(
            "--payout-mode",
            help=(
                "Reward feature mode: 'legacy' (nine-mine term, constrained 1.18 diamond), "
                "'all8' (eight-mine data, estimated diamond multiplier), or 'mixed' (mixed 8/9 "
                "data with an estimated, support-gated nine-mine term)."
            ),
        ),
    ] = "legacy",
) -> None:
    """Compare H6 baseline, H6-aware belief play, PIMC lookahead, and the oracle."""
    from niko_sweeper.analytics.features import (  # noqa: PLC0415
        FeatureDataset,
        GameEndReason,
        all_safe_diamond_probability,
    )
    from niko_sweeper.analytics.generator_fitting import (  # noqa: PLC0415
        ObservedBoard,
        laplace_mine_prior,
    )
    from niko_sweeper.analytics.profitability import (  # noqa: PLC0415
        ProfitabilityConfig,
        RewardFeatureMode,
        compute_observed_profitability,
        fit_reward_config,
        simulate_profitability,
    )
    from niko_sweeper.analytics.report import _resolve_bet  # noqa: PLC0415
    from niko_sweeper.simulator.belief import (  # noqa: PLC0415
        H6BeliefSampler,
        H6MCMCSampler,
    )
    from niko_sweeper.simulator.oracle import oracle_summary  # noqa: PLC0415
    from niko_sweeper.simulator.pimc import PIMCPolicy  # noqa: PLC0415
    from niko_sweeper.simulator.strategy import (  # noqa: PLC0415
        BayesianGreedy,
        CashOutAtValue,
        CashOutPolicy,
        CornerFirst,
        EVGreedyCashOut,
        H6AwareGreedy,
        H6EVCashOut,
        MineBeliefSampler,
        Strategy,
    )
    from niko_sweeper.simulator.types import (  # noqa: PLC0415
        GeneratorConfig,
        GeneratorHypothesis,
    )

    games = _load_or_exit(jsonl, db)
    dataset = FeatureDataset.from_games(games)
    mode = RewardFeatureMode(payout_mode)
    diamond_probability = (
        all_safe_diamond_probability(games)
        if mode in (RewardFeatureMode.ALL8, RewardFeatureMode.MIXED)
        else None
    )
    reward_fit = fit_reward_config(
        dataset,
        feature_mode=mode,
        diamond_probability=diamond_probability,
    )
    if reward_fit.config is None:
        _fail("could not fit a reward config; strategy comparison needs known payouts")
    reward_config = reward_fit.config
    resolved_bet = bet if bet is not None else _resolve_bet(dataset)

    boards: list[ObservedBoard] = []
    skipped_boards = 0
    for game in games:
        try:
            boards.append(ObservedBoard.from_game(game))
        except ValueError:
            skipped_boards += 1
    mine_prior = laplace_mine_prior(boards) if boards else (0.5, 0.5)
    generator = GeneratorConfig(
        hypothesis=GeneratorHypothesis.H6,
        mine_prior=mine_prior,
    )
    belief_sampler: MineBeliefSampler
    aware_cash_out: CashOutPolicy
    if no_mcmc:
        belief_sampler = H6BeliefSampler(
            sample_count=h6_samples,
            mine_prior=mine_prior,
            seed=seed,
        )
        awareness = H6AwareGreedy(sampler=belief_sampler)
        aware_cash_out = EVGreedyCashOut()
        sampler_description = f"5.8A rejection sampler ({h6_samples} particles)"
    else:
        belief_sampler = H6MCMCSampler(
            sample_count=mcmc_samples,
            burn_in=mcmc_burn_in,
            mine_prior=mine_prior,
            seed=seed,
        )
        awareness = H6AwareGreedy(sampler=belief_sampler)
        aware_cash_out = H6EVCashOut(sampler=belief_sampler)
        sampler_description = f"H6 MCMC ({mcmc_samples} samples, {mcmc_burn_in} burn-in)"
    baseline_strategy = Strategy(
        first_click=CornerFirst(),
        continuation=BayesianGreedy(),
        cash_out=EVGreedyCashOut(),
        mine_prior=mine_prior,
    )
    aware_strategy = Strategy(
        first_click=CornerFirst(),
        continuation=awareness,
        cash_out=aware_cash_out,
        mine_prior=mine_prior,
    )
    threshold_strategy = (
        None
        if cash_out_value is None
        else Strategy(
            first_click=CornerFirst(),
            continuation=awareness,
            cash_out=CashOutAtValue(cash_out_value),
            mine_prior=mine_prior,
        )
    )
    pimc_strategy: Strategy | None = None
    if pimc:
        pimc_policy = PIMCPolicy(
            worlds=pimc_worlds,
            actions=pimc_actions,
            max_rollout_steps=pimc_max_steps,
            mine_prior=mine_prior,
            seed=seed,
            sampler=H6MCMCSampler(
                sample_count=max(mcmc_samples, pimc_worlds),
                burn_in=mcmc_burn_in,
                mine_prior=mine_prior,
            ),
        )
        pimc_strategy = Strategy(
            first_click=CornerFirst(),
            continuation=pimc_policy,
            cash_out=pimc_policy,
            mine_prior=mine_prior,
        )
    profitability_config = ProfitabilityConfig(
        bet=resolved_bet,
        games_per_hour=games_per_hour,
        simulations=simulations,
        seed=seed,
    )
    try:
        baseline = simulate_profitability(
            generator, baseline_strategy, reward_config, profitability_config
        )
        aware = simulate_profitability(
            generator, aware_strategy, reward_config, profitability_config
        )
        threshold = (
            None
            if threshold_strategy is None
            else simulate_profitability(
                generator,
                threshold_strategy,
                reward_config,
                profitability_config,
            )
        )
        pimc_result = (
            None
            if pimc_strategy is None
            else simulate_profitability(
                generator,
                pimc_strategy,
                reward_config,
                profitability_config,
            )
        )
        oracle = oracle_summary(
            generator,
            reward_config,
            resolved_bet,
            oracle_games,
            seed,
        )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))

    observed = (
        compute_observed_profitability(
            dataset,
            games_per_hour=games_per_hour,
            seed=seed,
        )
        if any(game.payout_known for game in dataset.games)
        else None
    )

    console.print(
        f"Bet {resolved_bet}; generator H6; mine prior "
        f"P(8)={mine_prior[0]:.4f}, P(9)={mine_prior[1]:.4f}; "
        f"seed {seed}; {simulations} simulations; {oracle_games} oracle games; "
        f"{sampler_description}; {games_per_hour} games/hour."
    )
    if skipped_boards:
        console.print(
            f"[yellow]Warning:[/yellow] {skipped_boards} games had no bomb cells and were "
            "skipped when deriving the mine prior."
        )
    for warning in reward_fit.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")

    table = Table(title="Strategy comparison")
    table.add_column("Strategy")
    table.add_column("Mean net", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("Net/hour", justify="right")
    table.add_column("Bomb", justify="right")
    table.add_column("Cash-out", justify="right")
    table.add_column("Perfect", justify="right")

    if observed is not None:
        total = observed.games
        table.add_row(
            "observed",
            str(observed.mean_net),
            f"{observed.ci_low} to {observed.ci_high}",
            str(observed.net_per_hour),
            f"{observed.end_reason_counts[GameEndReason.BOMB] / total:.3f}",
            f"{observed.end_reason_counts[GameEndReason.CASH_OUT] / total:.3f}",
            f"{observed.end_reason_counts[GameEndReason.PERFECT_CLEAR] / total:.3f}",
        )
    else:
        table.add_row("observed", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a")

    for label, simulation in (
        ("H6 baseline", baseline),
        ("H6-aware", aware),
    ):
        summary = simulation.summary
        table.add_row(
            label,
            str(summary.mean_net),
            f"{summary.ci_low} to {summary.ci_high}",
            str(simulation.net_per_hour),
            f"{summary.bomb_rate:.3f}",
            f"{summary.cash_out_rate:.3f}",
            f"{summary.perfect_clear_rate:.3f}",
        )
    if threshold is not None:
        summary = threshold.summary
        table.add_row(
            f"H6-aware threshold {cash_out_value}",
            str(summary.mean_net),
            f"{summary.ci_low} to {summary.ci_high}",
            str(threshold.net_per_hour),
            f"{summary.bomb_rate:.3f}",
            f"{summary.cash_out_rate:.3f}",
            f"{summary.perfect_clear_rate:.3f}",
        )
    if pimc_result is not None:
        summary = pimc_result.summary
        table.add_row(
            f"PIMC lookahead ({pimc_worlds}w/{pimc_actions}a/{pimc_max_steps}s)",
            str(summary.mean_net),
            f"{summary.ci_low} to {summary.ci_high}",
            str(pimc_result.net_per_hour),
            f"{summary.bomb_rate:.3f}",
            f"{summary.cash_out_rate:.3f}",
            f"{summary.perfect_clear_rate:.3f}",
        )

    oracle_net_per_hour = oracle.mean_net * Decimal(games_per_hour)
    table.add_row(
        "oracle upper bound",
        str(oracle.mean_net),
        f"{oracle.ci_low} to {oracle.ci_high}",
        str(oracle_net_per_hour),
        f"{oracle.bomb_rate:.3f}",
        f"{oracle.cash_out_rate:.3f}",
        f"{oracle.perfect_clear_rate:.3f}",
    )
    console.print(table)

    headroom = oracle.mean_net - aware.summary.mean_net
    console.print(
        f"Headroom = oracle - H6-aware = {headroom} per game "
        f"({headroom * Decimal(games_per_hour)} per hour)."
    )
    if pimc_result is not None:
        pimc_headroom = oracle.mean_net - pimc_result.summary.mean_net
        console.print(
            f"PIMC headroom = oracle - PIMC = {pimc_headroom} per game "
            f"({pimc_headroom * Decimal(games_per_hour)} per hour); "
            f"PIMC - H6-aware = {pimc_result.summary.mean_net - aware.summary.mean_net}."
        )
    primary_label, primary_summary = (
        ("PIMC", pimc_result.summary) if pimc_result is not None else ("H6-aware", aware.summary)
    )
    verdict = _verdict(primary_summary.ci_low, primary_summary.ci_high)
    caveat = (
        f"PIMC over {pimc_worlds} sampled worlds with a greedy rollout is an approximation, "
        "not the exact optimal POMDP."
        if pimc_result is not None
        else "No PIMC row was requested; enable --pimc for lookahead."
    )
    console.print(f"Verdict ({primary_label}): {verdict}. Caveat: {caveat}")


def _verdict(ci_low: Decimal, ci_high: Decimal) -> str:
    """Classify a strategy's 95% mean-net CI as positive, negative, or inconclusive."""
    if ci_low > 0:
        return f"positive, 95% CI {ci_low} to {ci_high}"
    if ci_high < 0:
        return f"negative, 95% CI {ci_low} to {ci_high}"
    return f"inconclusive, 95% CI {ci_low} to {ci_high}"


_PRIOR_LENGTH = 2


def _parse_prior(raw: str) -> tuple[float, float]:
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != _PRIOR_LENGTH:
        _fail("--prior must contain two comma-separated probabilities, e.g. 0.5,0.5")
    try:
        first, second = float(parts[0]), float(parts[1])
    except ValueError:
        _fail("--prior values must be numbers")
    if not (0.0 <= first <= 1.0 and 0.0 <= second <= 1.0) or first + second <= 0.0:
        _fail("--prior values must be probabilities in [0, 1] with a positive sum")
    return first, second


@app.command()
def solve(
    board_json: Annotated[
        Path,
        typer.Option(
            "--board-json",
            help="JSON file containing a board.",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    mine_count: Annotated[
        int | None,
        typer.Option("--mine-count", help="Known mine count: 8 or 9."),
    ] = None,
    prior: Annotated[
        str, typer.Option("--prior", help="Mine-count prior as P(8),P(9).")
    ] = "0.5,0.5",
) -> None:
    """Solve a board and print hidden-cell probabilities."""
    if mine_count is not None and mine_count not in (8, 9):
        _fail("--mine-count must be 8 or 9")
    mine_prior = _parse_prior(prior)

    try:
        board = Board.from_json(board_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _fail(f"could not load board: {exc}")
    if not any(cell.state is CellState.HIDDEN for cell in board.cells):
        console.print("No hidden cells to solve.")
        return

    try:
        result = solve_board(
            SolveRequest(board=board, mine_count=mine_count, mine_prior=mine_prior)
        )
    except (SolverError, SolveBudgetExceededError) as exc:
        _fail(str(exc))

    table = Table(title="Hidden-cell probabilities")
    table.add_column("Cell")
    table.add_column("Safe probability", justify="right")
    table.add_column("Mine probability", justify="right")
    ordered = sorted(
        result.probabilities.items(),
        key=lambda item: (-(1.0 - item[1]), item[0].index),
    )
    for coord, mine_probability in ordered:
        table.add_row(
            f"({coord.col}, {coord.row})",
            f"{1.0 - mine_probability:.4f}",
            f"{mine_probability:.4f}",
        )
    console.print(table)
    console.print(f"Method: {result.method}")
    console.print(
        "Safe cells: " + (", ".join(f"({c.col}, {c.row})" for c in result.safe_cells) or "none")
    )
    console.print(
        "Mine cells: " + (", ".join(f"({c.col}, {c.row})" for c in result.mine_cells) or "none")
    )
    if result.best_click is None:
        console.print("Best click: none")
    else:
        console.print(
            f"Best click: ({result.best_click.col}, {result.best_click.row}) "
            f"with survival {result.best_click_survival:.4f}"
        )


CutOption = Annotated[
    list[str] | None,
    typer.Option("--cut", help="Excluded interval START-END in seconds; repeatable."),
]


CUT_PARTS: int = 2


def _parse_cut(raw: str) -> tuple[float, float]:
    parts = [part.strip() for part in raw.split("-")]
    if len(parts) != CUT_PARTS or not all(parts):
        _fail(f"invalid --cut {raw!r}; expected START-END, e.g. 38-39")
    try:
        start, end = float(parts[0]), float(parts[1])
    except ValueError:
        _fail(f"invalid --cut {raw!r}; bounds must be numbers")
    if start < 0 or end <= start:
        _fail(f"invalid --cut {raw!r}; expected 0 <= START < END")
    return start, end


def _crop_config(  # noqa: PLR0913, PLR0917 - CLI options map directly to the crop profile
    video: Path,
    left_px: int,
    right_px: int,
    top_px: int,
    bottom_px: int,
    start_sec: float,
    end_sec: float | None,
    cuts: list[str] | None,
    step: float,
    crop_name: str = "cli",
    board_scale: float = 1.0,
) -> IngestConfig:
    from niko_sweeper.ingest.config import CropProfile, IngestConfig  # noqa: PLC0415

    crop = CropProfile(
        name=crop_name,
        left_px=left_px,
        right_px=right_px,
        top_px=top_px,
        bottom_px=bottom_px,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    return IngestConfig(
        video_path=video,
        crop=crop,
        cuts=tuple(_parse_cut(raw) for raw in (cuts or [])),
        step_sec=step,
        board_scale=board_scale,
    )


@ingest_app.command("run")
def ingest_run(  # noqa: PLR0913, PLR0917 - CLI options are the public interface
    video: Annotated[
        Path,
        typer.Option(
            "--video",
            help="Recorded video to ingest.",
            exists=True,
            readable=True,
            dir_okay=False,
        ),
    ],
    left_px: Annotated[int, typer.Option("--left-px", min=0)],
    right_px: Annotated[int, typer.Option("--right-px", min=0)],
    top_px: Annotated[int, typer.Option("--top-px", min=0)] = 0,
    bottom_px: Annotated[int, typer.Option("--bottom-px", min=0)] = 0,
    start_sec: Annotated[float, typer.Option("--start-sec", min=0.0)] = 0.0,
    end_sec: Annotated[float | None, typer.Option("--end-sec", min=0.0)] = None,
    cuts: CutOption = None,
    step: Annotated[float, typer.Option("--step", min=0.001)] = 1.0,
    crop_name: Annotated[
        str,
        typer.Option("--crop-name", help="Stored crop-profile name for this geometry."),
    ] = "cli",
    board_scale: Annotated[
        float,
        typer.Option(
            "--board-scale",
            min=0.001,
            help="Board geometry scale relative to the original 60x32 sample.",
        ),
    ] = 1.0,
    bet_map: Annotated[
        Path | None,
        typer.Option(
            "--bet-map",
            help="Local sidecar with non-BOOM bets in video appearance order.",
            exists=True,
            readable=True,
            dir_okay=False,
        ),
    ] = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="JSONL output file.", dir_okay=False),
    ] = Path("data/games.jsonl"),
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Optional SQLite database file.", dir_okay=False),
    ] = None,
    debug_dir: Annotated[
        Path | None,
        typer.Option("--debug-dir", help="Optional directory for calibration images."),
    ] = None,
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", min=1, help="Stop after N sampled frames."),
    ] = None,
    ocr_dedup_window: Annotated[
        float,
        typer.Option(
            "--ocr-dedup-window",
            min=0.0,
            help="Skip OCR for an unchanged board seen within this many seconds.",
        ),
    ] = 0.0,
    require_header: Annotated[
        bool,
        typer.Option("--require-header", help="Reject boards without a readable outcome header."),
    ] = False,
    min_confidence: Annotated[
        float,
        typer.Option(
            "--min-confidence",
            min=0.0,
            max=1.0,
            help="Reject games below this combined confidence.",
        ),
    ] = 0.0,
) -> None:
    """Decode a video, parse final boards, and write validated games."""
    from niko_sweeper.ingest.bets import read_bet_map  # noqa: PLC0415
    from niko_sweeper.ingest.persistence import persist_games  # noqa: PLC0415
    from niko_sweeper.ingest.pipeline import (  # noqa: PLC0415
        ingest_video,
        probe_video_metadata,
        write_games_jsonl,
    )

    try:
        config = _crop_config(
            video,
            left_px,
            right_px,
            top_px,
            bottom_px,
            start_sec,
            end_sec,
            cuts,
            step,
            crop_name,
            board_scale,
        )
        resolved_bets = read_bet_map(bet_map) if bet_map is not None else None
        result = ingest_video(
            config,
            max_frames=max_frames,
            debug_dir=debug_dir,
            ocr_dedup_window_sec=ocr_dedup_window,
            require_header=require_header,
            min_confidence=min_confidence,
            bet_map=resolved_bets,
        )
        persisted: PersistResult | None = None
        if db is not None:
            counters = {
                "frames_seen": result.frames_seen,
                "boards_found": result.boards_found,
                "games": len(result.games),
                "duplicates": result.duplicates,
                "rejected": len(result.rejected),
            }
            for reason, count in result.rejection_counts.items():
                counters[f"rejected:{reason}"] = count
            persisted = persist_games(
                result.games,
                config,
                probe_video_metadata(video),
                db,
                counters=counters,
            )
            profile_id = persisted.crop_profile.id
            output_games = [
                game.model_copy(
                    update={
                        "provenance": game.provenance.model_copy(
                            update={"crop_profile_id": profile_id}
                        )
                    }
                )
                for game in result.games
            ]
        else:
            output_games = list(result.games)
        write_games_jsonl(output_games, out)
    except (OSError, RuntimeError, ValueError) as exc:
        _fail(str(exc))

    summary = Table(title="Ingest summary")
    summary.add_column("Metric")
    summary.add_column("Value", justify="right")
    summary.add_row("Frames", str(result.frames_seen))
    summary.add_row("Boards", str(result.boards_found))
    summary.add_row("Games", str(len(result.games)))
    summary.add_row("Duplicates", str(result.duplicates))
    summary.add_row("Rejected", str(len(result.rejected)))
    console.print(summary)

    if result.rejection_counts:
        reasons = Table(title="Rejections")
        reasons.add_column("Reason")
        reasons.add_column("Count", justify="right")
        for reason, count in sorted(result.rejection_counts.items()):
            reasons.add_row(reason, str(count))
        console.print(reasons)

    console.print(f"JSONL: {out}")
    if persisted is not None:
        state = "skipped (completed)" if persisted.skipped else "completed"
        console.print(
            f"Database: {db} job {persisted.job.id} {state}; games added {persisted.games_added}"
        )
    if result.warnings:
        console.print(f"[yellow]Warnings:[/yellow] {len(result.warnings)}")


@ingest_app.command("calibrate")
def ingest_calibrate(  # noqa: PLR0913, PLR0917 - CLI options are the public interface
    video: Annotated[
        Path,
        typer.Option(
            "--video",
            help="Recorded video to calibrate against.",
            exists=True,
            readable=True,
            dir_okay=False,
        ),
    ],
    left_px: Annotated[int, typer.Option("--left-px", min=0)],
    right_px: Annotated[int, typer.Option("--right-px", min=0)],
    top_px: Annotated[int, typer.Option("--top-px", min=0)] = 0,
    bottom_px: Annotated[int, typer.Option("--bottom-px", min=0)] = 0,
    start_sec: Annotated[float, typer.Option("--start-sec", min=0.0)] = 0.0,
    end_sec: Annotated[float | None, typer.Option("--end-sec", min=0.0)] = None,
    cuts: CutOption = None,
    step: Annotated[float, typer.Option("--step", min=0.001)] = 1.0,
    crop_name: Annotated[
        str,
        typer.Option("--crop-name", help="Crop-profile name to show in calibration."),
    ] = "cli",
    board_scale: Annotated[
        float,
        typer.Option(
            "--board-scale",
            min=0.001,
            help="Board geometry scale relative to the original 60x32 sample.",
        ),
    ] = 1.0,
    time_sec: Annotated[float | None, typer.Option("--time", min=0.0)] = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="Overlay PNG output file.", dir_okay=False),
    ] = Path("data/calibration.png"),
) -> None:
    """Render detection and OCR output for one frame."""
    from niko_sweeper.ingest.board import (  # noqa: PLC0415
        BoardGeometry,
        annotate_detections,
        detect_boards,
    )
    from niko_sweeper.ingest.frames import frame_at  # noqa: PLC0415
    from niko_sweeper.ingest.ocr import (  # noqa: PLC0415
        ocr_board_header,
        ocr_board_wallet,
        parse_header,
        parse_wallet,
    )

    target = start_sec if time_sec is None else time_sec
    try:
        config = _crop_config(
            video,
            left_px,
            right_px,
            top_px,
            bottom_px,
            start_sec,
            end_sec,
            cuts,
            step,
            crop_name,
            board_scale,
        )
        geometry = BoardGeometry.from_scale(board_scale)
        frame = frame_at(config, target)
        if frame is None:
            _fail(f"no frame at {target:.3f}s for this crop, time range, or cut set")
        boards = detect_boards(frame.image, geometry)
        overlay = annotate_detections(frame.image, boards, geometry)
        out.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image  # noqa: PLC0415

        Image.fromarray(overlay).save(out)
    except (OSError, RuntimeError, ValueError) as exc:
        _fail(str(exc))

    console.print(f"Frame: {frame.time_sec:.3f}s, boards: {len(boards)}")
    for board in boards:
        header_text = ocr_board_header(frame.image, board.top, board_scale)
        wallet_text = ocr_board_wallet(frame.image, board.top, board_scale)
        header = parse_header(header_text.text, header_text.confidence) if header_text else None
        wallet = (
            parse_wallet(wallet_text.text, wallet_text.confidence, validate_bet=False)
            if wallet_text
            else None
        )
        console.print(f"top={board.top} grid={'/'.join(board.grid_rows())}")
        console.print(
            "header: " + (f"{header.reason.value} ({header.raw_text!r})" if header else "none")
        )
        console.print(
            "wallet: "
            + (f"balance={wallet.balance} net={wallet.net} bet={wallet.bet}" if wallet else "none")
        )
    console.print(f"Overlay: {out}")


app.add_typer(ingest_app, name="ingest")
