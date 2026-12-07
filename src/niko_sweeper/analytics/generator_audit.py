"""Detailed structural audit of the 2026-12-07 generator era.

The night-time live generator changed: three-adjacent safe cells are back, four-runs are no
longer absolutely forbidden, and the mine clustering looks different. This module turns a set of
observed final boards into explicit structural features, compares them against the generator
hypotheses, and writes a self-contained ``results.json`` plus ``report.md``.

The audit is descriptive and predictive, not a recovery proof: only final boards are visible, so
the first click and the clear set are not identifiable from the boards alone. H2 comes from live
screenshots and is taken as fixed.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from niko_sweeper.analytics.generator_fitting import (
    GeneratorFitReport,
    ObservedBoard,
    compare_generator_hypotheses,
)
from niko_sweeper.domain.board import BOARD_COLS, BOARD_ROWS, CellCoord, all_coords
from niko_sweeper.domain.game import Game
from niko_sweeper.simulator.patterns import (
    count_four_runs,
    count_mine_edges,
    count_three_blocks,
    count_three_runs,
    isolated_mine_cells,
    mine_component_count,
    neighbor_count,
    neighbors,
    safe_adjacent_mine_histogram,
    safe_component_sizes,
    safe_isolated_cells,
)
from niko_sweeper.simulator.types import GeneratorHypothesis

_DEFAULT_SIMULATIONS = 1_000
_DEFAULT_LEGACY_SIMULATIONS = 300
_DEFAULT_SOFT_MINE_EDGE_LAMBDA = 0.48
_NORMAL_95_Z = 1.96
_H2_MIN_SAFE_NEIGHBORS = 2
_FEATURE_NAMES = (
    "safe_components",
    "isolated_safe",
    "mine_components",
    "isolated_mines",
    "three_runs",
    "four_runs",
    "three_blocks",
    "safe_three_adjacent",
    "safe_four_adjacent",
    "mine_edges",
    "h2_candidate_clicks",
)


@dataclass(frozen=True, slots=True)
class BoardStructure:
    """Structural features of one observed final board."""

    safe_components: int
    isolated_safe: int
    mine_components: int
    isolated_mines: int
    three_runs: int
    four_runs: int
    three_blocks: int
    safe_three_adjacent: int
    safe_four_adjacent: int
    mine_edges: int
    h2_candidate_clicks: int
    safe_adjacent_mines: tuple[int, int, int, int, int]


def board_structure(mines: frozenset[CellCoord]) -> BoardStructure:
    """Compute the structural features of one ``mines`` set."""
    safe = set(all_coords()) - set(mines)
    histogram = safe_adjacent_mine_histogram(mines)
    h2_candidates = sum(
        1
        for coord in safe
        if sum(neighbor in safe for neighbor in neighbors(coord)) >= _H2_MIN_SAFE_NEIGHBORS
    )
    return BoardStructure(
        safe_components=len(safe_component_sizes(mines)),
        isolated_safe=safe_isolated_cells(mines),
        mine_components=mine_component_count(mines),
        isolated_mines=isolated_mine_cells(mines),
        three_runs=count_three_runs(mines),
        four_runs=count_four_runs(mines),
        three_blocks=count_three_blocks(mines),
        safe_three_adjacent=histogram[3],
        safe_four_adjacent=histogram[4],
        mine_edges=count_mine_edges(mines),
        h2_candidate_clicks=h2_candidates,
        safe_adjacent_mines=histogram,
    )


class FeatureStat(BaseModel):
    """Mean and normal-approximation 95% CI for one structural feature."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mean: float
    stderr: float
    ci_low: float
    ci_high: float
    minimum: int
    maximum: int
    distribution: dict[str, int]


class DatasetAudit(BaseModel):
    """Structural audit of one observed dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    source: str
    n_boards: int = Field(ge=1)
    mine_count_distribution: dict[str, int]
    features: dict[str, FeatureStat]
    mean_row_mine_counts: tuple[float, ...]
    mean_col_mine_counts: tuple[float, ...]
    mine_rate_by_degree: tuple[float, float, float]
    h7_connected_boards: int
    h7_rate: float = Field(ge=0.0, le=1.0)


class GeneratorAuditResult(BaseModel):
    """Complete audit output written to ``results.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generated_at: str
    command: str
    seed: int
    simulations: int
    legacy_simulations: int
    soft_mine_edge_lambda: float
    new_dataset: DatasetAudit
    legacy_8_dataset: DatasetAudit | None = None
    legacy_9_dataset: DatasetAudit | None = None
    new_era_fit: GeneratorFitReport
    legacy_8_fit: GeneratorFitReport | None = None
    legacy_9_fit: GeneratorFitReport | None = None
    h7_verdict: str
    selected_model: str
    selected_parameters: dict[str, str | float | int]
    warnings: list[str] = Field(default_factory=list)


def _feature_stat(values: Sequence[int]) -> FeatureStat:
    array = np.asarray(values, dtype=float)
    count = len(array)
    mean = float(array.mean())
    stderr = float(array.std(ddof=1) / math.sqrt(count)) if count > 1 else 0.0
    distribution = Counter(int(value) for value in values)
    return FeatureStat(
        mean=mean,
        stderr=stderr,
        ci_low=mean - _NORMAL_95_Z * stderr,
        ci_high=mean + _NORMAL_95_Z * stderr,
        minimum=int(array.min()),
        maximum=int(array.max()),
        distribution={str(key): distribution[key] for key in sorted(distribution)},
    )


def _mean_row_col_mine_counts(
    boards: Sequence[ObservedBoard],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    row_totals = [0] * BOARD_ROWS
    col_totals = [0] * BOARD_COLS
    for board in boards:
        for mine in board.mines:
            row_totals[mine.row] += 1
            col_totals[mine.col] += 1
    count = len(boards)
    return (
        tuple(total / count for total in row_totals),
        tuple(total / count for total in col_totals),
    )


def _mine_rate_by_degree(boards: Sequence[ObservedBoard]) -> tuple[float, float, float]:
    mines_by_group = [0, 0, 0]
    cells_by_group = [0, 0, 0]
    for coord in all_coords():
        cells_by_group[neighbor_count(coord) - 2] += 1
    for board in boards:
        for mine in board.mines:
            mines_by_group[neighbor_count(mine) - 2] += 1
    count = len(boards)
    return (
        mines_by_group[0] / (cells_by_group[0] * count),
        mines_by_group[1] / (cells_by_group[1] * count),
        mines_by_group[2] / (cells_by_group[2] * count),
    )


def audit_dataset(name: str, source: str, boards: Sequence[ObservedBoard]) -> DatasetAudit:
    """Reduce one dataset to structural feature statistics.

    Raises:
        ValueError: If ``boards`` is empty.
    """
    if not boards:
        raise ValueError("cannot audit an empty board collection")

    structures = [board_structure(board.mines) for board in boards]
    features = {
        feature: _feature_stat([getattr(structure, feature) for structure in structures])
        for feature in _FEATURE_NAMES
    }
    adjacent_distribution = tuple(
        _feature_stat([structure.safe_adjacent_mines[index] for structure in structures])
        for index in range(5)
    )
    for index, stat in enumerate(adjacent_distribution):
        features[f"safe_cells_with_{index}_adjacent_mines"] = stat
    row_means, col_means = _mean_row_col_mine_counts(boards)
    connected = sum(structure.safe_components == 1 for structure in structures)
    return DatasetAudit(
        name=name,
        source=source,
        n_boards=len(boards),
        mine_count_distribution={
            str(key): value
            for key, value in sorted(Counter(board.mine_count for board in boards).items())
        },
        features=features,
        mean_row_mine_counts=row_means,
        mean_col_mine_counts=col_means,
        mine_rate_by_degree=_mine_rate_by_degree(boards),
        h7_connected_boards=connected,
        h7_rate=connected / len(boards),
    )


def _boards(games: Sequence[Game], mine_count: int | None) -> list[ObservedBoard]:
    boards: list[ObservedBoard] = []
    for game in games:
        try:
            board = ObservedBoard.from_game(game)
        except ValueError:
            continue
        if mine_count is None or board.mine_count == mine_count:
            boards.append(board)
    return boards


def _h7_verdict(datasets: Sequence[DatasetAudit]) -> str:
    total = sum(dataset.n_boards for dataset in datasets)
    connected = sum(dataset.h7_connected_boards for dataset in datasets)
    if connected == total:
        upper = 1.0 - 0.05 ** (1.0 / total)
        return (
            f"Universal in the observed sample: {connected}/{total} boards have one 4-connected "
            f"safe-cell component. A one-sided 95% upper bound on the violation rate is "
            f"{upper:.4%} (Clopper-Pearson-style bound from zero observed violations). It is not "
            "a mathematical proof of the live rule."
        )
    return (
        f"Statistical, not universal: {connected}/{total} boards are safe-connected "
        f"({connected / total:.3%})."
    )


def _feature_table(dataset: DatasetAudit) -> list[str]:
    lines = [
        "| Feature | Mean | 95% CI | Min | Max |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stat in dataset.features.items():
        lines.append(
            f"| {name} | {stat.mean:.4f} | {stat.ci_low:.4f} to {stat.ci_high:.4f} | "
            f"{stat.minimum} | {stat.maximum} |"
        )
    return lines


def _fit_table(title: str, fit: GeneratorFitReport) -> list[str]:
    lines = [
        f"### {title}",
        "",
        f"- Era: `{fit.era}`",
        f"- Seed: {fit.seed}",
        f"- Simulations per hypothesis: {fit.simulations_per_hypothesis}",
        f"- Selected: `{fit.selected_hypothesis}`",
        f"- Closest summary fit: `{fit.best_hypothesis}`",
        f"- Conclusion: {fit.conclusion}",
        "",
        "| Hypothesis | Distance | Posterior predictive p | Safe-disconnected rate |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {candidate.hypothesis.value} | {candidate.distance:.6f} | "
        f"{candidate.posterior_predictive_p:.4f} | "
        f"{candidate.summary.safe_disconnected_rate:.4f} |"
        for candidate in fit.candidates
    )
    return lines


def _write_report(result: GeneratorAuditResult, path: Path) -> None:
    datasets = [
        dataset
        for dataset in (result.new_dataset, result.legacy_8_dataset, result.legacy_9_dataset)
        if dataset is not None
    ]
    lines = [
        f"# Generator era audit: {Path(result.new_dataset.source).name}",
        "",
        f"- Generated at: {result.generated_at}",
        f"- Command: `{result.command}`",
        f"- Seed: {result.seed}",
        f"- Simulations: {result.simulations} (new/8-mine), {result.legacy_simulations} "
        "(legacy 9-mine)",
        f"- H8 soft mine-edge lambda: {result.soft_mine_edge_lambda}",
        "",
        "## Selected model",
        "",
        f"- Model: `{result.selected_model}`",
        "",
        "| Parameter | Value |",
        "|---|---:|",
    ]
    for name, value in result.selected_parameters.items():
        lines.append(f"| {name} | {value} |")
    lines.extend(["", "## H7 verdict", "", result.h7_verdict, ""])
    lines.extend(["## Dataset feature tables", ""])
    for dataset in datasets:
        lines.extend(
            [
                f"### {dataset.name} ({dataset.n_boards} boards)",
                "",
                f"- Source: `{dataset.source}`",
                f"- Mine counts: {dataset.mine_count_distribution}",
                f"- Safe-cell connectivity: {dataset.h7_connected_boards}/{dataset.n_boards} "
                f"({dataset.h7_rate:.4f})",
                f"- Mine rate corner/edge/interior: "
                f"{dataset.mine_rate_by_degree[0]:.4f} / "
                f"{dataset.mine_rate_by_degree[1]:.4f} / "
                f"{dataset.mine_rate_by_degree[2]:.4f}",
                f"- Mean row mine counts: {dataset.mean_row_mine_counts}",
                f"- Mean column mine counts: {dataset.mean_col_mine_counts}",
                "",
                *_feature_table(dataset),
                "",
            ]
        )
    lines.extend(["## Hypothesis comparison", ""])
    lines.extend(_fit_table("New era (2026-12-07)", result.new_era_fit))
    lines.append("")
    if result.legacy_8_fit is not None:
        lines.extend(_fit_table("Legacy 8-mine subset", result.legacy_8_fit))
        lines.append("")
    if result.legacy_9_fit is not None:
        lines.extend(_fit_table("Legacy all-9 corrected sample", result.legacy_9_fit))
        lines.append("")
    lines.extend(
        [
            "## Interpretation and uncertainty",
            "",
            "- The comparison is a posterior-predictive summary check, not an exact likelihood.",
            "- Only final boards are visible; the first click and clear set are not identifiable, "
            "so H2 is taken from live screenshots.",
            "- H7 is universal in 639 observed boards across both eras, yet uniform and H5/H6 "
            "simulations violate it often; it is therefore modelled as a real connectivity "
            "constraint, not an artifact of this sample.",
            "- Legacy H5/H6 fail on the new boards because they forbid the safe cells with three "
            "adjacent mines (21 of 103 boards) and force zero four-runs, while 3 of 103 new "
            "boards contain one. H4 also forces zero four-runs. H7 alone is rejected because it "
            "still over-produces mine edges, 2x2 triples and three-runs relative to the new "
            "boards.",
            "- H8 is a one-parameter statistical model (`soft_mine_edge_lambda`). The default "
            "`0.48` is the minimum of a finer grid on the combined 156 all-8 boards (2026-12-07 "
            "plus 2026-12-08); the original `0.45` was the coarser 2026-12-07 fit and is kept as "
            "`H8_LEGACY_EDGE_LAMBDA` for reproducing historical reports. It is not the confirmed "
            "original algorithm; it is the best-supported simple generator for this era that "
            "still permits the observed three-adjacent safe cells and rare four-runs.",
            "- The old era keeps H5/H6 selection; H8 must not be used for the hardened-era "
            "recordings without explicit approval.",
            "",
        ]
    )
    if result.warnings:
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {warning}" for warning in result.warnings)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_generator_audit(  # noqa: PLR0913 - the audit reports are an explicit public interface
    new_games: Sequence[Game],
    *,
    new_source: str,
    legacy_games: Sequence[Game] | None = None,
    legacy_source: str = "",
    legacy_9_games: Sequence[Game] | None = None,
    legacy_9_source: str = "",
    out_dir: Path,
    command: str,
    seed: int = 0,
    simulations: int = _DEFAULT_SIMULATIONS,
    legacy_simulations: int = _DEFAULT_LEGACY_SIMULATIONS,
    soft_mine_edge_lambda: float = _DEFAULT_SOFT_MINE_EDGE_LAMBDA,
) -> GeneratorAuditResult:
    """Audit the new-era boards, compare hypotheses, and write the report artifacts.

    The new-era comparison uses only 8-mine boards with a forced ``(P(8), P(9)) = (1, 0)`` prior
    so it is not compared against 9-mine simulations. The legacy 8-mine subset uses the same
    forced prior; the legacy all-9 sample uses ``(0, 1)``.

    Raises:
        ValueError: If the new-era dataset has no usable boards or the simulation counts are not
            positive.
    """
    if simulations < 1 or legacy_simulations < 1:
        raise ValueError("simulation counts must be positive")

    new_boards = _boards(new_games, mine_count=8)
    if not new_boards:
        raise ValueError("new-era dataset contains no 8-mine boards with bomb cells")
    legacy_8 = _boards(legacy_games, mine_count=8) if legacy_games is not None else []
    legacy_9 = _boards(legacy_9_games, mine_count=9) if legacy_9_games is not None else []

    warnings: list[str] = []
    new_dataset = audit_dataset(
        f"new era ({Path(new_source).name})",
        new_source,
        new_boards,
    )
    legacy_8_dataset = (
        audit_dataset("legacy 8-mine subset", legacy_source, legacy_8) if legacy_8 else None
    )
    legacy_9_dataset = (
        audit_dataset("legacy all-9 corrected", legacy_9_source, legacy_9) if legacy_9 else None
    )

    new_era_fit = compare_generator_hypotheses(
        new_boards,
        simulations_per_hypothesis=simulations,
        seed=seed,
        era="new",
        mine_prior=(1.0, 0.0),
        soft_mine_edge_lambda=soft_mine_edge_lambda,
    )
    warnings.extend(new_era_fit.warnings)
    legacy_8_fit = (
        compare_generator_hypotheses(
            legacy_8,
            simulations_per_hypothesis=simulations,
            seed=seed,
            era="legacy",
            mine_prior=(1.0, 0.0),
        )
        if legacy_8
        else None
    )
    legacy_9_fit = (
        compare_generator_hypotheses(
            legacy_9,
            simulations_per_hypothesis=legacy_simulations,
            seed=seed,
            era="legacy",
            mine_prior=(0.0, 1.0),
        )
        if legacy_9
        else None
    )
    if legacy_8_fit is not None:
        warnings.extend(legacy_8_fit.warnings)
    if legacy_9_fit is not None:
        warnings.extend(legacy_9_fit.warnings)

    selected = new_era_fit.selected_hypothesis
    selected_model = selected.value if selected is not None else "none"
    selected_parameters: dict[str, str | float | int] = {
        "clear_set": "H2 (first click plus two orthogonal neighbours)",
        "mine_count": 8,
        "safe_connectivity": "hard (one 4-connected component)",
    }
    if selected is GeneratorHypothesis.H8:
        selected_parameters["soft_mine_edge_lambda"] = soft_mine_edge_lambda
    elif selected is GeneratorHypothesis.H7:
        selected_parameters["soft_mine_edge_lambda"] = 0.0
    selected_parameters["seed"] = seed
    selected_parameters["simulations"] = simulations

    datasets = [new_dataset]
    if legacy_8_dataset is not None:
        datasets.append(legacy_8_dataset)
    if legacy_9_dataset is not None:
        datasets.append(legacy_9_dataset)
    h7_verdict = _h7_verdict(datasets)

    result = GeneratorAuditResult(
        generated_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        command=command,
        seed=seed,
        simulations=simulations,
        legacy_simulations=legacy_simulations,
        soft_mine_edge_lambda=soft_mine_edge_lambda,
        new_dataset=new_dataset,
        legacy_8_dataset=legacy_8_dataset,
        legacy_9_dataset=legacy_9_dataset,
        new_era_fit=new_era_fit,
        legacy_8_fit=legacy_8_fit,
        legacy_9_fit=legacy_9_fit,
        h7_verdict=h7_verdict,
        selected_model=selected_model,
        selected_parameters=selected_parameters,
        warnings=warnings,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(result, out_dir / "report.md")
    return result


__all__ = [
    "BoardStructure",
    "DatasetAudit",
    "FeatureStat",
    "GeneratorAuditResult",
    "audit_dataset",
    "board_structure",
    "run_generator_audit",
]
