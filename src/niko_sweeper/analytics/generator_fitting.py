"""Simulation-based comparison of the H1/H2/H3/H4/H5/H6 board-generation hypotheses.

Observed final boards provide only the mine set and mine count. The comparison reduces each
dataset to a small summary vector (mine-count prior, mine rate by cell degree, mine-degree
histogram, orthogonal mine-pattern rates, the share of safe cells with 3+ adjacent mines, and
first-click neighbourhood rates when known) and asks whether each hypothesis predicts the
observed vector. This is an approximate posterior-predictive check, not an exact likelihood.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from niko_sweeper.domain.board import (
    BOARD_COLS,
    BOARD_ROWS,
    CELL_COUNT,
    CellCoord,
    all_coords,
)
from niko_sweeper.domain.enums import CellState
from niko_sweeper.domain.game import Game
from niko_sweeper.simulator.generator import generate_round
from niko_sweeper.simulator.patterns import (
    isolated_mine_cells,
    mine_component_count,
    safe_component_sizes,
    safe_isolated_cells,
)
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis

GeneratorEra = Literal["legacy", "new"]
_LEGACY_HYPOTHESES = (
    GeneratorHypothesis.H1,
    GeneratorHypothesis.H2,
    GeneratorHypothesis.H3,
    GeneratorHypothesis.H4,
    GeneratorHypothesis.H5,
    GeneratorHypothesis.H6,
)
_NEW_ERA_HYPOTHESES = (*_LEGACY_HYPOTHESES, GeneratorHypothesis.H7, GeneratorHypothesis.H8)
_DEFAULT_SOFT_MINE_EDGE_LAMBDA = 0.05

_MINE_COUNT_LOW = 8
_MINE_COUNT_HIGH = 9
_SEPARATION_ALPHA = 0.05
_BOOTSTRAP_REPLICATES = 200
_TIE_EPSILON = 1e-12
_SELECTION_EPSILON = 1e-9
_INSUFFICIENT_EVIDENCE = (
    "insufficient evidence; final boards alone may not distinguish H1/H2/H3/H4/H5/H6"
)
_THREE_RUN_LENGTH = 3
_FOUR_RUN_LENGTH = 4
_THREE_ADJACENT_THRESHOLD = 3
_BLOCK_SIZE = 2
_BLOCK_THREE_MINES = 3


def _degree(coord: CellCoord) -> int:
    count = 0
    for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS:
            count += 1
    return count


def _degree_group(coord: CellCoord) -> int:
    """Return 0 for corners, 1 for edges, and 2 for interior cells."""
    return _degree(coord) - 2


def _neighbors(coord: CellCoord) -> frozenset[CellCoord]:
    result: set[CellCoord] = set()
    for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS:
            result.add(CellCoord(col=col, row=row))
    return frozenset(result)


def _mine_grid(mines: frozenset[CellCoord]) -> list[list[bool]]:
    grid = [[False] * BOARD_COLS for _ in range(BOARD_ROWS)]
    for mine in mines:
        grid[mine.row][mine.col] = True
    return grid


def _safe_cells_with_three_adjacent_mines(mines: frozenset[CellCoord]) -> int:
    """Count safe cells with at least three orthogonal mine neighbours.

    Mines are excluded: H5/H6 constrain the numbers a player could reveal, so only non-mine
    cells matter.
    """
    count = 0
    for coord in all_coords():
        if coord in mines:
            continue
        if len(mines & _neighbors(coord)) >= _THREE_ADJACENT_THRESHOLD:
            count += 1
    return count


def _straight_window_count(grid: list[list[bool]], run_length: int) -> int:
    """Count straight orthogonal mine windows of ``run_length`` cells."""
    count = 0
    for row in range(BOARD_ROWS):
        for start_col in range(BOARD_COLS - run_length + 1):
            count += all(grid[row][start_col + offset] for offset in range(run_length))
    for col in range(BOARD_COLS):
        for start_row in range(BOARD_ROWS - run_length + 1):
            count += all(grid[start_row + offset][col] for offset in range(run_length))
    return count


def _three_block_count(grid: list[list[bool]]) -> int:
    """Count 2x2 blocks that contain at least three mines."""
    count = 0
    for row in range(BOARD_ROWS - _BLOCK_SIZE + 1):
        for col in range(BOARD_COLS - _BLOCK_SIZE + 1):
            block_total = sum(
                grid[row + drow][col + dcol]
                for drow in range(_BLOCK_SIZE)
                for dcol in range(_BLOCK_SIZE)
            )
            count += block_total >= _BLOCK_THREE_MINES
    return count


def _adjacency_edge_count(grid: list[list[bool]]) -> int:
    """Count unordered orthogonal mine-mine edges."""
    count = 0
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            if not grid[row][col]:
                continue
            if col + 1 < BOARD_COLS and grid[row][col + 1]:
                count += 1
            if row + 1 < BOARD_ROWS and grid[row + 1][col]:
                count += 1
    return count


def _pattern_counts(mines: frozenset[CellCoord]) -> tuple[int, int, bool, int]:
    """Return ``(three_runs, three_blocks, has_four_run, adjacency_edges)`` for one board.

    A three-run is a straight orthogonal window of three cells that are all mines; a four-run
    is the same for four cells. Three-blocks count 2x2 blocks with at least three mines.
    Adjacency counts unordered orthogonal mine-mine edges.
    """
    grid = _mine_grid(mines)
    return (
        _straight_window_count(grid, _THREE_RUN_LENGTH),
        _three_block_count(grid),
        _straight_window_count(grid, _FOUR_RUN_LENGTH) > 0,
        _adjacency_edge_count(grid),
    )


class ObservedBoard(BaseModel):
    """A final board reduced to its mines and optional first click."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mines: frozenset[CellCoord]
    mine_count: int = Field(ge=_MINE_COUNT_LOW, le=_MINE_COUNT_HIGH)
    first_click: CellCoord | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if len(self.mines) != self.mine_count:
            raise ValueError("mine set size does not match mine_count")
        board_coords = frozenset(all_coords())
        if not self.mines <= board_coords:
            raise ValueError("mine set contains a coordinate outside the board")
        if self.first_click is not None and self.first_click not in board_coords:
            raise ValueError("first_click is outside the board")
        if self.first_click is not None and self.first_click in self.mines:
            raise ValueError("first_click must be safe and cannot be inside the mine set")
        return self

    @classmethod
    def from_game(cls, game: Game, first_click: CellCoord | None = None) -> Self:
        """Extract mines from a final board with bomb cells.

        The bot reveals the whole board after wins and losses alike, so both outcomes are
        accepted as long as at least one bomb cell is present.

        Raises:
            ValueError: If the board contains no bomb cells.
        """
        bombs = frozenset(cell.coord for cell in game.board.cells if cell.state is CellState.BOMB)
        if not bombs:
            raise ValueError("board contains no bomb cells")
        return cls(mines=bombs, mine_count=len(bombs), first_click=first_click)


class BoardSummary(BaseModel):
    """Summary vector used to compare observed and simulated mine placements.

    The pattern fields are means per board, except ``four_run_rate`` which is the fraction of
    boards with any orthogonal four-in-a-row mine run. ``three_plus_safe_rate`` is the fraction
    of safe (non-mine) cells with at least three orthogonal mine neighbours, averaged over
    boards; H5 and the observed boards require it to be zero.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_boards: int = Field(ge=1)
    mine_count_prior: tuple[float, float]
    mine_rate_by_degree: tuple[float, float, float]
    mine_degree_distribution: tuple[float, float, float]
    three_run_rate: float = Field(ge=0.0)
    three_block_rate: float = Field(ge=0.0)
    four_run_rate: float = Field(ge=0.0, le=1.0)
    three_plus_safe_rate: float = Field(ge=0.0, le=1.0)
    adjacency_rate: float = Field(ge=0.0)
    safe_disconnected_rate: float = Field(ge=0.0, le=1.0)
    isolated_safe_rate: float = Field(ge=0.0)
    mine_component_rate: float = Field(ge=0.0)
    isolated_mine_rate: float = Field(ge=0.0)
    first_click_neighbor_rate: float | None = None
    first_click_rest_rate: float | None = None


def laplace_mine_prior(boards: Sequence[ObservedBoard]) -> tuple[float, float]:
    """Return the Laplace-smoothed ``(P(8), P(9))`` prior over observed boards."""
    count_eight = sum(board.mine_count == _MINE_COUNT_LOW for board in boards)
    count_nine = sum(board.mine_count == _MINE_COUNT_HIGH for board in boards)
    total = count_eight + count_nine + 2
    return ((count_eight + 1) / total, (count_nine + 1) / total)


def summarize_boards(boards: Sequence[ObservedBoard]) -> BoardSummary:
    """Reduce observed or simulated boards to the comparison summary vector.

    Raises:
        ValueError: If ``boards`` is empty.
    """
    if not boards:
        raise ValueError("cannot summarize an empty board collection")

    coords = all_coords()
    cells_by_group = [0, 0, 0]
    for coord in coords:
        cells_by_group[_degree_group(coord)] += 1

    mines_by_group = [0, 0, 0]
    mines_by_degree = [0, 0, 0]
    neighbor_mines = 0
    neighbor_cells = 0
    rest_mines = 0
    rest_cells = 0
    first_click_boards = 0
    three_runs = 0
    three_blocks = 0
    four_run_boards = 0
    three_plus_safe_fraction_sum = 0.0
    adjacency_edges = 0
    disconnected_safe_boards = 0
    isolated_safe_cells = 0
    mine_components = 0
    isolated_mines = 0

    for board in boards:
        for mine in board.mines:
            group = _degree_group(mine)
            mines_by_group[group] += 1
            mines_by_degree[_degree(mine) - 2] += 1

        board_three_runs, board_three_blocks, board_four_run, board_adjacency = _pattern_counts(
            board.mines
        )
        three_runs += board_three_runs
        three_blocks += board_three_blocks
        four_run_boards += board_four_run
        adjacency_edges += board_adjacency
        safe_cells = CELL_COUNT - board.mine_count
        three_plus_safe_fraction_sum += (
            _safe_cells_with_three_adjacent_mines(board.mines) / safe_cells
        )
        disconnected_safe_boards += len(safe_component_sizes(board.mines)) > 1
        isolated_safe_cells += safe_isolated_cells(board.mines)
        mine_components += mine_component_count(board.mines)
        isolated_mines += isolated_mine_cells(board.mines)

        if board.first_click is not None:
            first_click_boards += 1
            neighbors = _neighbors(board.first_click)
            nearby = len(board.mines & neighbors)
            neighbor_mines += nearby
            neighbor_cells += len(neighbors)
            rest_mines += len(board.mines) - nearby
            rest_cells += CELL_COUNT - len(neighbors)

    board_count = len(boards)
    mine_rate_by_degree = (
        mines_by_group[0] / (cells_by_group[0] * board_count),
        mines_by_group[1] / (cells_by_group[1] * board_count),
        mines_by_group[2] / (cells_by_group[2] * board_count),
    )
    total_mines = sum(mines_by_group)
    mine_degree_distribution = (
        mines_by_degree[0] / total_mines,
        mines_by_degree[1] / total_mines,
        mines_by_degree[2] / total_mines,
    )
    neighbor_rate = neighbor_mines / neighbor_cells if neighbor_cells else None
    rest_rate = rest_mines / rest_cells if rest_cells else None

    return BoardSummary(
        n_boards=board_count,
        mine_count_prior=laplace_mine_prior(boards),
        mine_rate_by_degree=mine_rate_by_degree,
        mine_degree_distribution=mine_degree_distribution,
        three_run_rate=three_runs / board_count,
        three_block_rate=three_blocks / board_count,
        four_run_rate=four_run_boards / board_count,
        three_plus_safe_rate=three_plus_safe_fraction_sum / board_count,
        adjacency_rate=adjacency_edges / board_count,
        safe_disconnected_rate=disconnected_safe_boards / board_count,
        isolated_safe_rate=isolated_safe_cells / board_count,
        mine_component_rate=mine_components / board_count,
        isolated_mine_rate=isolated_mines / board_count,
        first_click_neighbor_rate=neighbor_rate,
        first_click_rest_rate=rest_rate,
    )


def summary_distance(
    left: BoardSummary,
    right: BoardSummary,
    *,
    include_connectivity: bool = True,
) -> float:
    """Return the Euclidean distance between two summary vectors.

    Pattern rates are always compared; first-click components are included only when both
    summaries contain them. The safe-cell connectivity and mine-component components are
    included only when ``include_connectivity`` is true. Legacy-era comparisons keep them out so
    their H1-H6 distances stay comparable with earlier reports; new-era comparisons include them
    because H7/H8 make connectivity a modelling target.
    """
    components: list[tuple[float, float]] = [
        *zip(left.mine_count_prior, right.mine_count_prior, strict=True),
        *zip(left.mine_rate_by_degree, right.mine_rate_by_degree, strict=True),
        *zip(left.mine_degree_distribution, right.mine_degree_distribution, strict=True),
        (left.three_run_rate, right.three_run_rate),
        (left.three_block_rate, right.three_block_rate),
        (left.four_run_rate, right.four_run_rate),
        (left.three_plus_safe_rate, right.three_plus_safe_rate),
        (left.adjacency_rate, right.adjacency_rate),
    ]
    if include_connectivity:
        components.extend(
            [
                (left.safe_disconnected_rate, right.safe_disconnected_rate),
                (left.isolated_safe_rate, right.isolated_safe_rate),
                (left.mine_component_rate, right.mine_component_rate),
                (left.isolated_mine_rate, right.isolated_mine_rate),
            ]
        )
    if left.first_click_neighbor_rate is not None and right.first_click_neighbor_rate is not None:
        components.append((left.first_click_neighbor_rate, right.first_click_neighbor_rate))
    if left.first_click_rest_rate is not None and right.first_click_rest_rate is not None:
        components.append((left.first_click_rest_rate, right.first_click_rest_rate))

    differences = np.asarray(
        [left_value - right_value for left_value, right_value in components],
        dtype=float,
    )
    return float(np.linalg.norm(differences))


class HypothesisFit(BaseModel):
    """One hypothesis compared against the observed summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hypothesis: GeneratorHypothesis
    distance: float
    posterior_predictive_p: float = Field(ge=0.0, le=1.0)
    summary: BoardSummary


class GeneratorFitReport(BaseModel):
    """Comparison of generator hypotheses against observed boards.

    In the legacy era the comparison covers H1-H6 and selects H5, the legacy hardened hard rule,
    unless H6 has a lower summary distance. H6 is a soft statistical refinement of H5, not a
    confirmed rule; H5 remains the legacy hard baseline. H1-H4 are proxy candidates and are never
    selected. In the ``new`` era the comparison adds H7 (safe-cell connectivity baseline) and H8
    (connectivity plus soft mine-edge dispersion, now a mixed 8/9 model); H8 is selected only when
    it improves on H7. H8 is a statistical model, not a confirmed original algorithm.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_summary: BoardSummary
    candidates: list[HypothesisFit]
    best_hypothesis: GeneratorHypothesis | None = None
    selected_hypothesis: GeneratorHypothesis | None = None
    selection_reason: str = ""
    conclusion: str
    first_click_known: bool
    seed: int
    simulations_per_hypothesis: int
    era: GeneratorEra = "legacy"
    soft_mine_edge_lambda: float = _DEFAULT_SOFT_MINE_EDGE_LAMBDA
    warnings: list[str] = Field(default_factory=list)


def _coerce_observed(
    observed: ObservedBoard | Sequence[ObservedBoard],
) -> list[ObservedBoard]:
    if isinstance(observed, ObservedBoard):
        return [observed]
    boards = list(observed)
    if not boards:
        raise ValueError("at least one observed board is required")
    return boards


def _simulate_boards(
    config: GeneratorConfig,
    first_click_pool: Sequence[CellCoord],
    count: int,
    rng: random.Random,
    include_first_click: bool,
) -> list[ObservedBoard]:
    boards: list[ObservedBoard] = []
    for _ in range(count):
        first_click = rng.choice(first_click_pool)
        generated = generate_round(config, first_click, rng)
        boards.append(
            ObservedBoard(
                mines=generated.mines,
                mine_count=generated.mine_count,
                first_click=first_click if include_first_click else None,
            )
        )
    return boards


def _posterior_predictive_p(
    observed_summary: BoardSummary,
    simulated_boards: Sequence[ObservedBoard],
    simulated_summary: BoardSummary,
    seed: int,
    *,
    include_connectivity: bool,
) -> tuple[float, float]:
    observed_distance = summary_distance(
        observed_summary,
        simulated_summary,
        include_connectivity=include_connectivity,
    )
    rng = np.random.default_rng(seed % (2**64))
    sample_size = observed_summary.n_boards
    at_least_as_extreme = 0
    for _ in range(_BOOTSTRAP_REPLICATES):
        indices = rng.integers(0, len(simulated_boards), size=sample_size)
        replicate = [simulated_boards[int(index)] for index in indices]
        replicate_distance = summary_distance(
            summarize_boards(replicate),
            simulated_summary,
            include_connectivity=include_connectivity,
        )
        if replicate_distance >= observed_distance:
            at_least_as_extreme += 1
    return observed_distance, at_least_as_extreme / _BOOTSTRAP_REPLICATES


def _select_new_era_hypothesis(
    candidates: Sequence[HypothesisFit],
    warnings: list[str],
) -> tuple[GeneratorHypothesis | None, str]:
    """Select H8 only when it improves on the H7 connectivity baseline.

    H7 is the universal connectivity constraint; H8 is the soft dispersion refinement for the
    2026-12-07 era. H1-H6 are never selected in the new era: H5/H6 forbid the three-adjacent safe
    cells that the new boards contain, and H1-H4 are legacy proxies.
    """
    by_hypothesis = {candidate.hypothesis: candidate for candidate in candidates}
    h7 = by_hypothesis.get(GeneratorHypothesis.H7)
    h8 = by_hypothesis.get(GeneratorHypothesis.H8)

    if h7 is None:
        if h8 is not None:
            warnings.append(
                "H7 was absent from the candidates; H8 is used as the connectivity-plus-"
                "dispersion model. H8 is statistical, not a confirmed rule."
            )
            return (
                GeneratorHypothesis.H8,
                "H8 is selected because H7 was unavailable. H8 keeps the connectivity "
                "constraint and adds a soft mine-edge penalty; it is not a confirmed rule.",
            )
        warnings.append("H7 and H8 were absent from the candidates; no new-era rule was selected.")
        return None, "no new-era candidate was available"

    if h8 is not None and h8.distance < h7.distance - _SELECTION_EPSILON:
        warnings.append(
            "H8 is a statistical model of the 2026-12-07 era, not a confirmed original "
            "algorithm; H7 remains the connectivity baseline."
        )
        return (
            GeneratorHypothesis.H8,
            f"H8 is selected because its summary distance ({h8.distance:.4f}) is lower than "
            f"H7's ({h7.distance:.4f}). H8 keeps the universal safe-cell connectivity constraint "
            "and adds a soft mine-edge dispersion penalty; this is a statistical model, not a "
            "confirmed rule, and H7 remains the connectivity baseline.",
        )

    improvement = (
        "H8 was not available as a candidate"
        if h8 is None
        else (
            f"H8 does not improve on H7 (H7 distance {h7.distance:.4f}, H8 distance "
            f"{h8.distance:.4f})"
        )
    )
    warnings.append(
        "H7 is enforced as the connectivity baseline; H8 is a soft new-era refinement only, "
        "and residual structural distance means the placement model is still approximate."
    )
    return (
        GeneratorHypothesis.H7,
        f"H7 is selected. {improvement}. H7 keeps the H2 clear set and requires all non-mine "
        "cells to form one 4-connected component. H5/H6 are legacy-era rules and are not "
        "selected for the new era.",
    )


def _select_hypothesis(
    best: HypothesisFit,
    candidates: Sequence[HypothesisFit],
    warnings: list[str],
    era: GeneratorEra = "legacy",
) -> tuple[GeneratorHypothesis | None, str]:
    """Pick the simulation rule for the requested era.

    Legacy: H6 only when it improves on H5, otherwise H5. H1-H4 are proxy candidates and are
    never selected. New: H8 only when it improves on H7, otherwise H7.
    """
    if era == "new":
        return _select_new_era_hypothesis(candidates, warnings)

    by_hypothesis = {candidate.hypothesis: candidate for candidate in candidates}
    h5 = by_hypothesis.get(GeneratorHypothesis.H5)
    h6 = by_hypothesis.get(GeneratorHypothesis.H6)

    if h5 is None:
        if h6 is not None:
            warnings.append(
                "H5 was absent from the candidates; H6 is used as the closer soft refinement "
                "of the H5 hard rule."
            )
            return (
                GeneratorHypothesis.H6,
                "H6 is selected because H5 was unavailable. H6 is a soft statistical refinement "
                "of H5, not a confirmed hard rule.",
            )
        warnings.append("H5 was absent from the candidates and no valid rule was selected.")
        return (
            None,
            "no valid candidate; H1-H4 are proxy hypotheses and cannot be selected",
        )

    if h6 is not None and h6.distance < h5.distance - _SELECTION_EPSILON:
        warnings.append(
            "H6 is a soft statistical refinement of H5, not a confirmed hard rule; H5 remains "
            "the hard baseline."
        )
        return (
            GeneratorHypothesis.H6,
            f"H6 is selected because its summary distance ({h6.distance:.4f}) is lower than "
            f"H5's ({h5.distance:.4f}). H6 keeps every H5 hard constraint and adds a soft "
            "three-run penalty; it is a statistical refinement, not a confirmed rule, and H5 "
            "remains the hard baseline.",
        )

    if h6 is None:
        improvement = "H6 was not available as a candidate"
    else:
        improvement = (
            f"H6 does not improve on H5 (H5 distance {h5.distance:.4f}, H6 distance "
            f"{h6.distance:.4f})"
        )

    if best.hypothesis is GeneratorHypothesis.H5:
        reason = (
            f"H5 is selected. {improvement}. H5 is the confirmed current/recorded hard rule "
            "(H2 clear set, no four-in-a-row, no safe cell with 3+ adjacent mines); H6 is a "
            "soft statistical refinement, not a confirmed rule."
        )
    else:
        reason = (
            f"H5 is selected. {improvement}. H5 is the confirmed current/recorded hard rule "
            "(H2 clear set, no four-in-a-row, no safe cell with 3+ adjacent mines). It is "
            f"selected for simulation even though {best.hypothesis.value} has a smaller summary "
            "distance; H1-H4 are proxy candidates and can violate a confirmed constraint."
        )
    warnings.append(
        "H5 is enforced as the current/recorded hard rule; H6 is a soft refinement only, and "
        "residual 3-run/adjacency distance means the placement model is still approximate."
    )
    return GeneratorHypothesis.H5, reason


def compare_generator_hypotheses(  # noqa: PLR0913 - explicit comparison parameters
    observed: ObservedBoard | Sequence[ObservedBoard],
    simulations_per_hypothesis: int = 200,
    seed: int = 0,
    *,
    era: GeneratorEra = "legacy",
    mine_prior: tuple[float, float] | None = None,
    soft_mine_edge_lambda: float = _DEFAULT_SOFT_MINE_EDGE_LAMBDA,
) -> GeneratorFitReport:
    """Compare observed final boards against generator hypotheses by summary distance.

    Every game whose final board exposes bombs is accepted, including wins. The observed
    mine-count prior is Laplace-smoothed and used to simulate every hypothesis, unless
    ``mine_prior`` overrides it (for example ``(1.0, 0.0)`` for an 8-mine-only comparison).

    The legacy era compares H1-H6: H4/H5/H6 reuse the H2 clear set; H4 rejects an orthogonal
    four-in-a-row mine run, H5 also rejects any safe cell with three or four adjacent mines, and
    H6 adds a soft three-run acceptance penalty. The new era adds H7, which requires the non-mine
    cells to form one 4-connected component, and H8, which keeps that constraint and softly
    penalises orthogonal mine-mine edges. Neither H7 nor H8 forbids three-adjacent safe cells or
    a rare four-run. When observed first clicks are known, simulations draw from that first-click
    pool and the first-click neighbourhood statistics participate in the distance; otherwise a
    uniform first click is used and those statistics are omitted with a warning.

    Raises:
        ValueError: If no observed boards are provided, the simulation count is not positive, the
            era is unknown, or the mine prior is invalid.
    """
    if simulations_per_hypothesis < 1:
        raise ValueError("simulations_per_hypothesis must be at least 1")
    if era not in ("legacy", "new"):
        raise ValueError(f"unknown generator era: {era}")
    boards = _coerce_observed(observed)
    observed_summary = summarize_boards(boards)
    prior = mine_prior if mine_prior is not None else laplace_mine_prior(boards)
    hypotheses = _LEGACY_HYPOTHESES if era == "legacy" else _NEW_ERA_HYPOTHESES
    known_clicks = [board.first_click for board in boards if board.first_click is not None]
    first_click_known = bool(known_clicks)
    first_click_pool = known_clicks if known_clicks else list(all_coords())

    warnings: list[str] = []
    if not first_click_known:
        warnings.append(
            "first click is unknown; first-click neighbourhood statistics were not compared"
        )
    elif len(known_clicks) != len(boards):
        warnings.append(
            f"only {len(known_clicks)} of {len(boards)} observed boards have a known first "
            "click; first-click statistics use the known subset"
        )

    candidates: list[HypothesisFit] = []
    for index, hypothesis in enumerate(hypotheses):
        simulation_rng = random.Random(seed + index)
        config = GeneratorConfig(
            hypothesis=hypothesis,
            mine_prior=prior,
            soft_mine_edge_lambda=soft_mine_edge_lambda,
        )
        simulated = _simulate_boards(
            config,
            first_click_pool,
            simulations_per_hypothesis,
            simulation_rng,
            include_first_click=first_click_known,
        )
        simulated_summary = summarize_boards(simulated)
        distance, p_value = _posterior_predictive_p(
            observed_summary,
            simulated,
            simulated_summary,
            seed + index * 1_000_003,
            include_connectivity=era == "new",
        )
        candidates.append(
            HypothesisFit(
                hypothesis=hypothesis,
                distance=distance,
                posterior_predictive_p=p_value,
                summary=simulated_summary,
            )
        )

    best = min(candidates, key=lambda candidate: candidate.distance)
    others = [candidate for candidate in candidates if candidate is not best]
    best_is_consistent = best.posterior_predictive_p >= _SEPARATION_ALPHA
    others_are_rejected = all(
        candidate.posterior_predictive_p < _SEPARATION_ALPHA for candidate in others
    )

    if not best_is_consistent:
        conclusion = "insufficient evidence; no hypothesis is consistent with the observed boards"
    elif others_are_rejected:
        rejected = ", ".join(
            candidate.hypothesis.value
            for candidate in others
            if candidate.posterior_predictive_p < _SEPARATION_ALPHA
        )
        conclusion = (
            f"supports {best.hypothesis.value}: observed boards are consistent with it "
            f"while {rejected} are rejected"
        )
    else:
        conclusion = _INSUFFICIENT_EVIDENCE

    selected, selection_reason = _select_hypothesis(best, candidates, warnings, era)

    if any(abs(candidate.distance - best.distance) <= _TIE_EPSILON for candidate in others):
        warnings.append("at least two hypotheses have the same summary distance")

    return GeneratorFitReport(
        observed_summary=observed_summary,
        candidates=candidates,
        best_hypothesis=best.hypothesis,
        selected_hypothesis=selected,
        selection_reason=selection_reason,
        conclusion=conclusion,
        first_click_known=first_click_known,
        seed=seed,
        simulations_per_hypothesis=simulations_per_hypothesis,
        era=era,
        soft_mine_edge_lambda=soft_mine_edge_lambda,
        warnings=warnings,
    )


__all__ = [
    "BoardSummary",
    "GeneratorEra",
    "GeneratorFitReport",
    "HypothesisFit",
    "ObservedBoard",
    "compare_generator_hypotheses",
    "laplace_mine_prior",
    "summarize_boards",
    "summary_distance",
]
