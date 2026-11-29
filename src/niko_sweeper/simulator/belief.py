"""H6-aware particle beliefs over hidden mines without leaking the true board.

The sampler only ever receives the player-visible :class:`~niko_sweeper.domain.board.Board`.
It re-runs the H6 generator under the observed constraints and rejects any candidate that
contradicts an opened cell. That makes the resulting particle set a legitimate belief a player
could form from the screen alone: no method in this module accepts or reads a generated round's
true mine set.

The clear set is the first click plus two orthogonal neighbours (H2), and the first click opens
all three clear cells. Therefore a candidate first click must already be an opened cell, and its
sampled clear set must be a subset of the opened cells; otherwise the candidate describes a
history the visible board could not have produced.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from niko_sweeper.domain.board import Board, CellCoord
from niko_sweeper.domain.enums import CellState
from niko_sweeper.simulator.generator import generate_round
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis

DEFAULT_SAMPLE_COUNT = 50
DEFAULT_MAX_ATTEMPTS = 2_000
DEFAULT_SOFT_THREE_RUN_LAMBDA = 1.0
_PRIOR_LENGTH = 2
_OPENED_STATES = frozenset({CellState.REVEALED, CellState.POST_LOSS})
_KNOWN_MINE_STATE = CellState.BOMB


def _validate_prior(prior: tuple[float, float]) -> tuple[float, float]:
    if len(prior) != _PRIOR_LENGTH:
        raise ValueError("mine_prior must contain P(8) and P(9)")
    if any(not (0.0 <= probability <= 1.0) for probability in prior):
        raise ValueError("mine_prior entries must be probabilities in [0, 1]")
    if prior[0] + prior[1] <= 0.0:
        raise ValueError("mine_prior must assign positive total probability")
    return prior


@dataclass(frozen=True)
class H6BeliefSample:
    """One complete H6 board consistent with the visible board.

    ``mines`` is the sampled hidden mine placement. ``first_click`` and ``clear_cells`` record
    the sampled generation history so callers can inspect the conditioning assumptions.
    """

    mines: frozenset[CellCoord]
    mine_count: int
    first_click: CellCoord
    clear_cells: frozenset[CellCoord]

    def __post_init__(self) -> None:
        if self.mine_count not in (8, 9):
            raise ValueError("mine_count must be 8 or 9")
        if len(self.mines) != self.mine_count:
            raise ValueError("mine set size does not match mine_count")
        if self.first_click not in self.clear_cells:
            raise ValueError("first_click must belong to clear_cells")
        if not self.clear_cells.isdisjoint(self.mines):
            raise ValueError("clear_cells must not contain mines")


@dataclass(frozen=True)
class H6BeliefSampler:
    """Draw a particle set of H6 mine placements conditioned on the visible board.

    ``sample_count`` is the requested number of unique mine sets. ``max_attempts`` bounds the
    total number of generator draws per :meth:`sample` call; exhausting it returns the unique
    particles found so far, or an empty tuple if none were accepted, never a guessed board.
    ``seed`` is used only when a caller does not pass an explicit ``rng``.
    """

    sample_count: int = DEFAULT_SAMPLE_COUNT
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    mine_prior: tuple[float, float] = (0.5, 0.5)
    soft_three_run_lambda: float = DEFAULT_SOFT_THREE_RUN_LAMBDA
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.sample_count < 1:
            raise ValueError("sample_count must be at least 1")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        _validate_prior(self.mine_prior)
        if not math.isfinite(self.soft_three_run_lambda) or self.soft_three_run_lambda < 0.0:
            raise ValueError("soft_three_run_lambda must be finite and non-negative")

    def sample(
        self,
        board: Board,
        rng: random.Random | None = None,
    ) -> tuple[H6BeliefSample, ...]:
        """Return up to ``sample_count`` unique H6 mine sets consistent with ``board``.

        Only cells exposed by the player (``REVEALED`` or ``POST_LOSS``) are treated as opened.
        A candidate is rejected when an opened cell is a mine, when a known number disagrees with
        the sampled placement, when the sampled clear set is not fully opened, or when a known
        bomb from the board is absent from the sample.

        Args:
            board: Player-visible board; it must not contain the true generated round.
            rng: Optional random source. When omitted, ``seed`` seeds a fresh generator.

        Returns:
            Unique accepted particles in first-acceptance order. Empty when nothing is accepted.
        """
        opened = tuple(cell.coord for cell in board.cells if cell.state in _OPENED_STATES)
        if not opened:
            return ()

        opened_set = frozenset(opened)
        known_mines = frozenset(
            cell.coord for cell in board.cells if cell.state is _KNOWN_MINE_STATE
        )
        number_constraints: dict[CellCoord, tuple[int | None, tuple[CellCoord, ...]]] = {
            cell.coord: (cell.adjacent_mines, board.neighbors(cell.coord))
            for cell in board.cells
            if cell.state in _OPENED_STATES and cell.adjacent_mines is not None
        }
        config = GeneratorConfig(
            hypothesis=GeneratorHypothesis.H6,
            mine_prior=self.mine_prior,
            soft_three_run_lambda=self.soft_three_run_lambda,
        )
        source = rng if rng is not None else random.Random(self.seed)

        unique: dict[frozenset[CellCoord], H6BeliefSample] = {}
        for _ in range(self.max_attempts):
            if len(unique) >= self.sample_count:
                break
            first_click = source.choice(opened)
            generated = generate_round(
                config,
                first_click,
                source,
                diamond_probability=0.0,
            )
            if not generated.clear_cells <= opened_set:
                continue
            if not known_mines <= generated.mines:
                continue
            if generated.mines & opened_set:
                continue
            if not _numbers_match(generated.mines, number_constraints):
                continue
            unique.setdefault(
                generated.mines,
                H6BeliefSample(
                    mines=generated.mines,
                    mine_count=generated.mine_count,
                    first_click=first_click,
                    clear_cells=generated.clear_cells,
                ),
            )
        return tuple(unique.values())


def _numbers_match(
    mines: frozenset[CellCoord],
    number_constraints: dict[CellCoord, tuple[int | None, tuple[CellCoord, ...]]],
) -> bool:
    """Return whether every known opened number matches the sampled mine placement."""
    for expected, neighbors in number_constraints.values():
        if sum(neighbor in mines for neighbor in neighbors) != expected:
            return False
    return True


def mine_probabilities(
    samples: Sequence[H6BeliefSample],
    hidden_cells: Iterable[CellCoord],
) -> dict[CellCoord, float]:
    """Return the sampled mine frequency for each hidden cell.

    An empty particle set yields an empty mapping. Callers must treat that as "no belief is
    available" and use a safe fallback rather than reading a zero probability as guaranteed
    safety.
    """
    hidden = tuple(hidden_cells)
    if not samples or not hidden:
        return {}
    total = len(samples)
    return {coord: sum(coord in sample.mines for sample in samples) / total for coord in hidden}


__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_SAMPLE_COUNT",
    "DEFAULT_SOFT_THREE_RUN_LAMBDA",
    "H6BeliefSample",
    "H6BeliefSampler",
    "mine_probabilities",
]
