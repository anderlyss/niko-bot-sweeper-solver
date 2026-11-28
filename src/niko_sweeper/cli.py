"""Typer command-line entry point."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.table import Table

from niko_sweeper import __version__
from niko_sweeper.domain.board import Board
from niko_sweeper.domain.enums import CellState
from niko_sweeper.domain.game import Game
from niko_sweeper.simulator.types import GeneratorHypothesis
from niko_sweeper.solver import SolveBudgetExceededError, SolveRequest, SolverError
from niko_sweeper.solver import solve as solve_board

app = typer.Typer(no_args_is_help=True, help="Niko Sweeper Solver command-line tools.")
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
def analyze(
    jsonl: JsonlOption = None,
    db: DbOption = None,
    games_per_hour: Annotated[
        int, typer.Option("--games-per-hour", min=1, help="Games played per hour.")
    ] = 20,
) -> None:
    """Summarize a dataset, payout fit, and observed profitability."""
    from niko_sweeper.analytics.features import FeatureDataset  # noqa: PLC0415
    from niko_sweeper.analytics.payout import fit_payout_models  # noqa: PLC0415
    from niko_sweeper.analytics.profitability import (  # noqa: PLC0415
        compute_observed_profitability,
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
    bet: Annotated[Decimal, typer.Option("--bet", help="Fixed bet used in simulation.")] = (
        Decimal("100")
    ),
    games_per_hour: Annotated[int, typer.Option("--games-per-hour", min=1)] = 20,
    simulations: Annotated[
        int, typer.Option("--simulations", min=1, help="Monte Carlo games per strategy.")
    ] = 500,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 0,
    generator_hypothesis: Annotated[
        GeneratorHypothesis | None,
        typer.Option(
            "--generator-hypothesis",
            help="Generator hypothesis to simulate; default: best fitted hypothesis, else H1.",
        ),
    ] = None,
) -> None:
    """Write a reproducible Markdown report, charts, and manifest."""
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
