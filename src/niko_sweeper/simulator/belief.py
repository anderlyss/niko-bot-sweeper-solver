"""H6-aware beliefs over hidden mines without leaking the true board.

Two samplers share the same no-leak contract: they only ever receive the player-visible
:class:`~niko_sweeper.domain.board.Board`. No method accepts or reads a generated round's true
mine set.

The first sampler is the Stage 5.8A rejection sampler. It re-runs the full H6 generator under the
observed constraints, which is simple but often exhausts late in a round. The second is a
Metropolis-Hastings sampler over hidden mine placements. It seeds from the solver's constraint
machinery instead of generating whole boards, then makes single mine/safe swaps. Its stationary
distribution is the H6 posterior restricted to the visible constraints:

    P(mines) proportional to exp(-lambda * n3(mines))

over placements that satisfy the opened numbers, the selected 8/9 mine total, and the H5 hard
constraints (no orthogonal four-run, no safe cell with three or more adjacent mines). The H2
clear-set/first-click prior is **not** separately modelled: the sampler conditions only on the
opened cells and their numbers, so the clear-set history is an approximation dropped in this
belief. This is documented so the policy is not mistaken for a full generative posterior.

A finite particle set cannot place a probability on unseen but possible states. Zero-frequency
cells are therefore smoothed with a Beta prior whose mean is the sampled hidden mine density and
whose strength is ``DEFAULT_PROBABILITY_PRIOR_STRENGTH``. A cell seen safe in every particle is
still given a small positive mine probability instead of an overconfident 0%.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from niko_sweeper.domain.board import Board, CellCoord
from niko_sweeper.domain.enums import CellState
from niko_sweeper.simulator.generator import generate_round
from niko_sweeper.simulator.patterns import (
    count_mine_edges as _count_mine_edges,
)
from niko_sweeper.simulator.patterns import (
    count_three_runs as _count_three_runs,
)
from niko_sweeper.simulator.patterns import (
    has_four_run as _has_four_run,
)
from niko_sweeper.simulator.patterns import (
    has_three_adjacent_safe_cell as _has_three_adjacent_safe_cell,
)
from niko_sweeper.simulator.patterns import (
    safe_component_count as _safe_component_count,
)
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis
from niko_sweeper.solver.constraints import (
    build_constraints,
    hidden_cells,
    known_bombs,
    propagate,
)
from niko_sweeper.solver.counting import RandomSampler
from niko_sweeper.solver.errors import UnsatisfiableBoardError

DEFAULT_SAMPLE_COUNT = 50
DEFAULT_MAX_ATTEMPTS = 2_000
DEFAULT_SOFT_THREE_RUN_LAMBDA = 1.0
DEFAULT_MCMC_SAMPLES = 200
DEFAULT_MCMC_BURN_IN = 200
DEFAULT_MCMC_SEED_ATTEMPTS = 200
DEFAULT_PROBABILITY_PRIOR_STRENGTH = 4.0
# The 2026-12-10 live version returns to mixed 8/9-mine generation. The H8 refit on the 81-board
# 2026-12-11 mixed sample (48 eights, 33 nines) puts the single-lambda minimum near 0.05; a
# count-specific lambda is not justified by the sample. The old all-8 fits are kept for
# reproducing historical reports and benchmarks: 0.48 (2026-12-07/08) and 0.45 (original
# 2026-12-07 coarse fit).
DEFAULT_H8_EDGE_LAMBDA = 0.05
H8_ALL8_EDGE_LAMBDA = 0.48
H8_LEGACY_EDGE_LAMBDA = 0.45
# Laplace-smoothed P(8), P(9) from the 2026-12-11 sample: (48+1)/83, (33+1)/83.
DEFAULT_H8_MINE_PRIOR = (49 / 83, 34 / 83)
_PRIOR_LENGTH = 2
_OPENED_STATES = frozenset({CellState.REVEALED, CellState.POST_LOSS})
_KNOWN_MINE_STATE = CellState.BOMB
_MINE_COUNTS = frozenset({8, 9})
_MCMC_SEED_MAX_NODES = 50_000


def _validate_prior(prior: tuple[float, float]) -> tuple[float, float]:
    if len(prior) != _PRIOR_LENGTH:
        raise ValueError("mine_prior must contain P(8) and P(9)")
    if any(not (0.0 <= probability <= 1.0) for probability in prior):
        raise ValueError("mine_prior entries must be probabilities in [0, 1]")
    if prior[0] + prior[1] <= 0.0:
        raise ValueError("mine_prior must assign positive total probability")
    if not any(probability > 0.0 for probability in prior):
        raise ValueError("mine_prior must assign positive probability to 8 or 9 mines")
    return prior


def _validate_lambda(value: float) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("soft_three_run_lambda must be finite and non-negative")
    return value


class MineSample(Protocol):
    """A sampled mine placement with its total mine count."""

    @property
    def mines(self) -> frozenset[CellCoord]: ...

    @property
    def mine_count(self) -> int: ...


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
class H6MCMCSample:
    """One mine placement drawn from the H6 MCMC belief.

    ``mines`` contains every mine (hidden and known bombs); ``mine_count`` is the sampled total,
    always 8 or 9. No clear-set or first-click history is attached because the MCMC target does
    not model it.
    """

    mines: frozenset[CellCoord]
    mine_count: int

    def __post_init__(self) -> None:
        if self.mine_count not in _MINE_COUNTS:
            raise ValueError("mine_count must be 8 or 9")
        if len(self.mines) != self.mine_count:
            raise ValueError("mine set size does not match mine_count")


@dataclass(frozen=True)
class H8MCMCSample:
    """One mine placement drawn from the H8 MCMC belief.

    ``mines`` contains every mine (hidden and known bombs). The 2026-12-10 version has 8 or 9
    mines, so ``mine_count`` may be either; H8 keeps the H7 safe-cell connectivity constraint
    while weighting placements by ``exp(-lambda * E)`` over orthogonal mine-mine edges. It
    deliberately does not enforce the legacy H5 no-four-run or no-3-adjacent rules. The default
    of eight preserves the historical all-8 API for callers that omit the count.
    """

    mines: frozenset[CellCoord]
    mine_count: int = 8

    def __post_init__(self) -> None:
        if self.mine_count not in _MINE_COUNTS:
            raise ValueError("mine_count must be 8 or 9")
        if len(self.mines) != self.mine_count:
            raise ValueError("mine set size does not match mine_count")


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
        _validate_lambda(self.soft_three_run_lambda)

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


@dataclass(frozen=True, slots=True)
class ParticleQuality:
    """Simple diversity diagnostics for a visible-board particle set."""

    samples: int
    unique_mine_sets: int
    effective_sample_size: float
    hidden_cells: int
    always_safe: int
    always_mine: int
    mean_mine_probability: float


def particle_quality(
    samples: Sequence[MineSample],
    hidden: Sequence[CellCoord],
) -> ParticleQuality:
    """Return uniqueness and boundary-frequency diagnostics for ``samples``.

    ``always_safe``/``always_mine`` count hidden cells whose state is unanimous across all
    particles. A large unanimous count can indicate overconfident or exhausted sampling; it is
    diagnostic, not a correctness proof.
    """
    if not samples:
        return ParticleQuality(0, 0, 0.0, len(hidden), 0, 0, 0.0)
    mine_counts = dict.fromkeys(hidden, 0)
    multiplicity: dict[frozenset[CellCoord], int] = {}
    for sample in samples:
        multiplicity[sample.mines] = multiplicity.get(sample.mines, 0) + 1
        for coord in hidden:
            if coord in sample.mines:
                mine_counts[coord] += 1
    total = len(samples)
    always_safe = sum(count == 0 for count in mine_counts.values())
    always_mine = sum(count == total for count in mine_counts.values())
    mean_probability = sum(count / total for count in mine_counts.values()) / len(hidden)
    squared_multiplicity = sum(count**2 for count in multiplicity.values())
    effective_sample_size = total**2 / squared_multiplicity
    return ParticleQuality(
        samples=total,
        unique_mine_sets=len(multiplicity),
        effective_sample_size=effective_sample_size,
        hidden_cells=len(hidden),
        always_safe=always_safe,
        always_mine=always_mine,
        mean_mine_probability=mean_probability,
    )


@dataclass(frozen=True)
class H6MCMCSampler:
    """Metropolis-Hastings sampler for the H6 posterior over hidden mines.

    For each feasible total (8 or 9) the sampler builds an independent chain that preserves the
    target mine count. A chain starts from a placement produced by the solver's constraint
    sampler, then proposes swaps of one mined hidden cell with one safe hidden cell. A swap is
    rejected unless the opened numbers and the H5 hard constraints still hold; otherwise it is
    accepted with probability ``exp(-lambda * (n3_new - n3_old))``.

    Samples from the chains are allocated in proportion to the player's 8/9 prior. The
    per-total normalizing constants are not estimated, so the mixture weights are the prior
    weights, not the exact posterior mine-count mass. This is a deliberate approximation.

    ``burn_in`` steps are discarded per chain. ``sample_count`` is the total number of states
    returned after burn-in. ``thinning`` retains every k-th post-burn-in state and costs
    ``sample_count * thinning`` steps. ``chains`` builds independent chains per mine total and
    splits that total's samples across them. ``max_seed_attempts`` bounds how many
    visible-consistent seeds are tried per chain before a chain is dropped. If no chain can be
    seeded, an empty tuple is returned; callers must fall back rather than guess.
    """

    sample_count: int = DEFAULT_MCMC_SAMPLES
    burn_in: int = DEFAULT_MCMC_BURN_IN
    thinning: int = 1
    chains: int = 1
    mine_prior: tuple[float, float] = (0.5, 0.5)
    soft_three_run_lambda: float = DEFAULT_SOFT_THREE_RUN_LAMBDA
    seed: int | None = None
    max_seed_attempts: int = DEFAULT_MCMC_SEED_ATTEMPTS

    def __post_init__(self) -> None:
        if self.sample_count < 1:
            raise ValueError("sample_count must be at least 1")
        if self.burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        if self.thinning < 1:
            raise ValueError("thinning must be at least 1")
        if self.chains < 1:
            raise ValueError("chains must be at least 1")
        if self.max_seed_attempts < 1:
            raise ValueError("max_seed_attempts must be at least 1")
        _validate_prior(self.mine_prior)
        _validate_lambda(self.soft_three_run_lambda)

    def sample(  # noqa: PLR0912 - explicit chain/seed/constraint branches
        self,
        board: Board,
        rng: random.Random | None = None,
    ) -> tuple[H6MCMCSample, ...]:
        """Return MCMC draws from the visible-constrained H6 belief.

        Args:
            board: Player-visible board. It is never combined with a generated true mine set.
            rng: Optional random source. When omitted, ``seed`` seeds a fresh generator.

        Returns:
            Post-burn-in states, possibly with repeated mine sets. Empty when no mine total can
            be seeded from the visible constraints.
        """
        source = rng if rng is not None else random.Random(self.seed)
        hidden = hidden_cells(board)
        if not hidden:
            return ()
        bombs = frozenset(known_bombs(board))
        hidden_positions = {coord: position for position, coord in enumerate(hidden)}

        try:
            raw_constraints = build_constraints(board, hidden_positions, bombs)
            propagation = propagate(raw_constraints)
        except UnsatisfiableBoardError:
            return ()

        fixed = propagation.fixed
        fixed_mines = frozenset(hidden[position] for position, is_mine in fixed.items() if is_mine)
        variable_positions = tuple(
            position for position in range(len(hidden)) if position not in fixed
        )
        variable_coords = tuple(hidden[position] for position in variable_positions)
        constraints = tuple(
            (tuple(sorted(constraint.cells)), constraint.required)
            for constraint in propagation.constraints
        )
        seed_sampler = RandomSampler(variable_positions, propagation.constraints)

        seeded_chains: list[tuple[int, frozenset[CellCoord]]] = []
        for total in sorted(_MINE_COUNTS):
            if self.mine_prior[total - 8] <= 0.0:
                continue
            target_variable = total - len(bombs) - len(fixed_mines)
            if target_variable < 0 or target_variable > len(variable_positions):
                continue
            for _chain in range(self.chains):
                seeded = _seed_chain(
                    total=total,
                    target_variable=target_variable,
                    seed_sampler=seed_sampler,
                    variable_coords=variable_coords,
                    fixed_mines=fixed_mines,
                    bombs=bombs,
                    rng=source,
                    attempts=self.max_seed_attempts,
                )
                if seeded is not None:
                    seeded_chains.append((total, seeded))

        if not seeded_chains:
            return ()

        total_allocations = _allocate_samples(
            self.sample_count,
            [self.mine_prior[total - 8] for total, _ in seeded_chains],
        )
        samples: list[H6MCMCSample] = []
        for (total, seed_mines), total_count in zip(
            seeded_chains,
            total_allocations,
            strict=True,
        ):
            if total_count <= 0:
                continue
            current = seed_mines
            current_new_runs = _count_three_runs(current)
            for _ in range(self.burn_in):
                current, current_new_runs = _mcmc_step(
                    current,
                    current_new_runs,
                    source,
                    variable_coords,
                    hidden,
                    constraints,
                    self.soft_three_run_lambda,
                )
            for _ in range(total_count * self.thinning):
                current, current_new_runs = _mcmc_step(
                    current,
                    current_new_runs,
                    source,
                    variable_coords,
                    hidden,
                    constraints,
                    self.soft_three_run_lambda,
                )
                if _ % self.thinning == self.thinning - 1:
                    samples.append(H6MCMCSample(mines=current, mine_count=total))
        return tuple(samples)


@dataclass(frozen=True)
class H8MCMCSampler:
    """Metropolis-Hastings sampler for the new-era H8 posterior over hidden mines.

    The 2026-12-10 era has 8 or 9 mines, so this sampler builds independent chains for every
    total with positive prior weight, like :class:`H6MCMCSampler`. Every chain is seeded from
    the solver's constraint machinery, rejecting seeds whose non-mine cells are not one
    4-connected component (H7). A proposal swaps one variable hidden mine with one variable
    hidden safe cell. It is rejected unless the opened numbers and the H7 connectivity
    constraint still hold; otherwise it is accepted with probability
    ``exp(-lambda * (E_new - E_old))``, where ``E`` is the number of unordered orthogonal
    mine-mine edges.

    The legacy H5 hard rules (no four-run, no safe cell with three or more adjacent mines) are
    deliberately **not** enforced: the new era re-allows three-adjacent safe cells and rare
    four-runs. The stationary target is therefore

        P(mines) proportional to exp(-lambda * E(mines))

    over visible-consistent, H7-connected placements with a fixed total. Samples are allocated
    across totals in proportion to ``mine_prior``; the per-total normalizers are not estimated,
    so this is the prior mixture, not exact posterior mine-count mass. ``lambda = 0`` reproduces
    the H7 baseline.

    The default lambda is ``DEFAULT_H8_EDGE_LAMBDA`` (0.05), refit on the 2026-12-11 mixed
    sample. ``H8_ALL8_EDGE_LAMBDA`` (0.48) and ``H8_LEGACY_EDGE_LAMBDA`` (0.45) are historical
    all-8 fits kept for reproducing old reports; use ``mine_prior=(1.0, 0.0)`` for all-8 work.
    Like the H6 sampler this drops the H2 clear-set/first-click prior.

    ``burn_in`` steps are discarded per chain. ``sample_count`` is the total number of states
    returned after burn-in. ``thinning`` retains every k-th post-burn-in state. ``chains``
    builds independent chains per mine total and splits that total's samples across them. If
    no chain can be seeded, an empty tuple is returned; callers must fall back rather than
    guess.
    """

    sample_count: int = DEFAULT_MCMC_SAMPLES
    burn_in: int = DEFAULT_MCMC_BURN_IN
    thinning: int = 1
    chains: int = 1
    mine_prior: tuple[float, float] = DEFAULT_H8_MINE_PRIOR
    soft_mine_edge_lambda: float = DEFAULT_H8_EDGE_LAMBDA
    seed: int | None = None
    max_seed_attempts: int = DEFAULT_MCMC_SEED_ATTEMPTS

    def __post_init__(self) -> None:
        if self.sample_count < 1:
            raise ValueError("sample_count must be at least 1")
        if self.burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        if self.thinning < 1:
            raise ValueError("thinning must be at least 1")
        if self.chains < 1:
            raise ValueError("chains must be at least 1")
        if self.max_seed_attempts < 1:
            raise ValueError("max_seed_attempts must be at least 1")
        _validate_prior(self.mine_prior)
        _validate_lambda(self.soft_mine_edge_lambda)

    def sample(  # noqa: PLR0912 - explicit total/seed/constraint branches
        self,
        board: Board,
        rng: random.Random | None = None,
    ) -> tuple[H8MCMCSample, ...]:
        """Return MCMC draws from the visible-constrained H8 belief.

        Args:
            board: Player-visible board. It is never combined with a generated true mine set.
            rng: Optional random source. When omitted, ``seed`` seeds a fresh generator.

        Returns:
            Post-burn-in states, possibly with repeated mine sets. Empty when no H7-valid
            placement can be seeded from the visible constraints.
        """
        source = rng if rng is not None else random.Random(self.seed)
        hidden = hidden_cells(board)
        if not hidden:
            return ()
        bombs = frozenset(known_bombs(board))
        hidden_positions = {coord: position for position, coord in enumerate(hidden)}

        try:
            raw_constraints = build_constraints(board, hidden_positions, bombs)
            propagation = propagate(raw_constraints)
        except UnsatisfiableBoardError:
            return ()

        fixed = propagation.fixed
        fixed_mines = frozenset(hidden[position] for position, is_mine in fixed.items() if is_mine)
        variable_positions = tuple(
            position for position in range(len(hidden)) if position not in fixed
        )
        variable_coords = tuple(hidden[position] for position in variable_positions)
        constraints = tuple(
            (tuple(sorted(constraint.cells)), constraint.required)
            for constraint in propagation.constraints
        )
        seed_sampler = RandomSampler(variable_positions, propagation.constraints)
        seeded_chains: list[tuple[int, frozenset[CellCoord]]] = []
        for total in sorted(_MINE_COUNTS):
            if self.mine_prior[total - 8] <= 0.0:
                continue
            target_variable = total - len(bombs) - len(fixed_mines)
            if target_variable < 0 or target_variable > len(variable_positions):
                continue
            for _chain in range(self.chains):
                seeded = _seed_h8_chain(
                    total=total,
                    target_variable=target_variable,
                    seed_sampler=seed_sampler,
                    variable_coords=variable_coords,
                    fixed_mines=fixed_mines,
                    bombs=bombs,
                    rng=source,
                    attempts=self.max_seed_attempts,
                )
                if seeded is not None:
                    seeded_chains.append((total, seeded))
        if not seeded_chains:
            return ()

        allocations = _allocate_samples(
            self.sample_count,
            [self.mine_prior[total - 8] for total, _ in seeded_chains],
        )
        samples: list[H8MCMCSample] = []
        for (total, seed_mines), chain_samples in zip(
            seeded_chains,
            allocations,
            strict=True,
        ):
            if chain_samples <= 0:
                continue
            current = seed_mines
            current_edges = _count_mine_edges(current)
            for _ in range(self.burn_in):
                current, current_edges = _h8_mcmc_step(
                    current,
                    current_edges,
                    source,
                    variable_coords,
                    hidden,
                    constraints,
                    self.soft_mine_edge_lambda,
                )
            for _ in range(chain_samples * self.thinning):
                current, current_edges = _h8_mcmc_step(
                    current,
                    current_edges,
                    source,
                    variable_coords,
                    hidden,
                    constraints,
                    self.soft_mine_edge_lambda,
                )
                if _ % self.thinning == self.thinning - 1:
                    samples.append(H8MCMCSample(mines=current, mine_count=total))
        return tuple(samples)


def _seed_chain(  # noqa: PLR0913 - explicit sampler context
    *,
    total: int,
    target_variable: int,
    seed_sampler: RandomSampler,
    variable_coords: tuple[CellCoord, ...],
    fixed_mines: frozenset[CellCoord],
    bombs: frozenset[CellCoord],
    rng: random.Random,
    attempts: int,
) -> frozenset[CellCoord] | None:
    """Draw a visible-consistent H5-valid seed, or ``None`` when seeding fails."""
    for _ in range(attempts):
        assignment = seed_sampler.sample(
            target_variable,
            rng,
            max_nodes=_MCMC_SEED_MAX_NODES,
        )
        if assignment is None:
            return None
        mines = set(bombs)
        mines.update(fixed_mines)
        mines.update(
            coord for coord, is_mine in zip(variable_coords, assignment, strict=True) if is_mine
        )
        candidate = frozenset(mines)
        if len(candidate) != total:
            continue
        if _is_h5_valid(candidate):
            return candidate
    return None


def _mcmc_step(  # noqa: PLR0913, PLR0917 - explicit proposal context
    current: frozenset[CellCoord],
    current_new_runs: int,
    rng: random.Random,
    variable_coords: tuple[CellCoord, ...],
    hidden: tuple[CellCoord, ...],
    constraints: tuple[tuple[tuple[int, ...], int], ...],
    soft_three_run_lambda: float,
) -> tuple[frozenset[CellCoord], int]:
    """Propose one mine/safe swap and return the accepted state with its three-run count."""
    mined = [coord for coord in variable_coords if coord in current]
    safe = [coord for coord in variable_coords if coord not in current]
    if not mined or not safe:
        return current, current_new_runs

    removed = rng.choice(mined)
    added = rng.choice(safe)
    proposed = (current - {removed}) | {added}
    if not _constraints_hold(proposed, hidden, constraints):
        return current, current_new_runs
    if not _is_h5_valid(proposed):
        return current, current_new_runs

    proposed_new_runs = _count_three_runs(proposed)
    difference = proposed_new_runs - current_new_runs
    if difference > 0 and soft_three_run_lambda > 0.0:
        acceptance = math.exp(-soft_three_run_lambda * difference)
        if rng.random() >= acceptance:
            return current, current_new_runs
    return proposed, proposed_new_runs


def _constraints_hold(
    mines: frozenset[CellCoord],
    hidden: tuple[CellCoord, ...],
    constraints: tuple[tuple[tuple[int, ...], int], ...],
) -> bool:
    """Return whether every simplified visible-number constraint still matches."""
    for positions, required in constraints:
        if sum(hidden[position] in mines for position in positions) != required:
            return False
    return True


def _is_h5_valid(mines: frozenset[CellCoord]) -> bool:
    """Return whether a placement satisfies both H5 hard constraints."""
    return not _has_four_run(mines) and not _has_three_adjacent_safe_cell(mines)


def _is_h7_valid(mines: frozenset[CellCoord]) -> bool:
    """Return whether the non-mine cells form exactly one 4-connected component."""
    return _safe_component_count(mines) == 1


def _seed_h8_chain(  # noqa: PLR0913 - explicit sampler context
    *,
    total: int,
    target_variable: int,
    seed_sampler: RandomSampler,
    variable_coords: tuple[CellCoord, ...],
    fixed_mines: frozenset[CellCoord],
    bombs: frozenset[CellCoord],
    rng: random.Random,
    attempts: int,
) -> frozenset[CellCoord] | None:
    """Draw a visible-consistent H7-connected seed for ``total`` mines, or ``None``."""
    for _ in range(attempts):
        assignment = seed_sampler.sample(
            target_variable,
            rng,
            max_nodes=_MCMC_SEED_MAX_NODES,
        )
        if assignment is None:
            return None
        mines = set(bombs)
        mines.update(fixed_mines)
        mines.update(
            coord for coord, is_mine in zip(variable_coords, assignment, strict=True) if is_mine
        )
        candidate = frozenset(mines)
        if len(candidate) != total:
            continue
        if _is_h7_valid(candidate):
            return candidate
    return None


def _h8_mcmc_step(  # noqa: PLR0913, PLR0917 - explicit proposal context
    current: frozenset[CellCoord],
    current_edges: int,
    rng: random.Random,
    variable_coords: tuple[CellCoord, ...],
    hidden: tuple[CellCoord, ...],
    constraints: tuple[tuple[tuple[int, ...], int], ...],
    soft_mine_edge_lambda: float,
) -> tuple[frozenset[CellCoord], int]:
    """Propose one mine/safe swap under H7 and return the accepted state with its edge count."""
    mined = [coord for coord in variable_coords if coord in current]
    safe = [coord for coord in variable_coords if coord not in current]
    if not mined or not safe:
        return current, current_edges

    removed = rng.choice(mined)
    added = rng.choice(safe)
    proposed = (current - {removed}) | {added}
    if not _constraints_hold(proposed, hidden, constraints):
        return current, current_edges
    if not _is_h7_valid(proposed):
        return current, current_edges

    proposed_edges = _count_mine_edges(proposed)
    difference = proposed_edges - current_edges
    if difference > 0 and soft_mine_edge_lambda > 0.0:
        acceptance = math.exp(-soft_mine_edge_lambda * difference)
        if rng.random() >= acceptance:
            return current, current_edges
    return proposed, proposed_edges


def _allocate_samples(sample_count: int, weights: Sequence[float]) -> list[int]:
    """Split ``sample_count`` across chains in proportion to positive weights.

    Every chain receives at least one sample. When ``sample_count`` is smaller than the number
    of chains, only the highest-weight chains are kept.
    """
    if not weights:
        return []
    order = sorted(range(len(weights)), key=lambda index: (-weights[index], index))
    keep = order[: min(sample_count, len(order))]
    if len(keep) == 1:
        allocations = [sample_count]
    else:
        kept_weights = [weights[index] for index in keep]
        total_weight = sum(kept_weights)
        raw = [sample_count * weight / total_weight for weight in kept_weights]
        allocations = [max(1, int(value)) for value in raw]
        remainder = sample_count - sum(allocations)
        if remainder > 0:
            fractional = sorted(
                range(len(raw)),
                key=lambda index: (-(raw[index] - int(raw[index])), index),
            )
            for index in fractional:
                if remainder == 0:
                    break
                allocations[index] += 1
                remainder -= 1
        elif remainder < 0:
            while remainder < 0:
                candidates = [index for index, value in enumerate(allocations) if value > 1]
                if not candidates:
                    break
                largest = max(candidates, key=lambda index: (allocations[index], -index))
                allocations[largest] -= 1
                remainder += 1

    result = [0] * len(weights)
    for index, allocation in zip(keep, allocations, strict=True):
        result[index] = allocation
    return result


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
    samples: Sequence[MineSample],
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


def smoothed_mine_probabilities(
    samples: Sequence[MineSample],
    hidden_cells: Iterable[CellCoord],
    prior_strength: float = DEFAULT_PROBABILITY_PRIOR_STRENGTH,
) -> dict[CellCoord, float]:
    """Return Beta-smoothed mine probabilities for each hidden cell.

    The Beta prior has mean equal to the sampled hidden mine density and total strength
    ``prior_strength``, so a cell seen safe in every particle still has a small positive mine
    probability. ``prior_strength=0`` reproduces the raw sampled frequency exactly.

    Raises:
        ValueError: If ``prior_strength`` is negative or not finite.
    """
    if not math.isfinite(prior_strength) or prior_strength < 0.0:
        raise ValueError("prior_strength must be finite and non-negative")

    hidden = tuple(hidden_cells)
    if not samples or not hidden:
        return {}
    if prior_strength == 0.0:
        return mine_probabilities(samples, hidden)

    total = len(samples)
    hidden_set = frozenset(hidden)
    hidden_mines = sum(len(sample.mines & hidden_set) for sample in samples)
    base_rate = hidden_mines / (total * len(hidden))
    alpha = prior_strength * base_rate
    beta = prior_strength * (1.0 - base_rate)
    denominator = total + alpha + beta
    return {
        coord: (sum(coord in sample.mines for sample in samples) + alpha) / denominator
        for coord in hidden
    }


__all__ = [
    "DEFAULT_H8_EDGE_LAMBDA",
    "DEFAULT_H8_MINE_PRIOR",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MCMC_BURN_IN",
    "DEFAULT_MCMC_SAMPLES",
    "DEFAULT_MCMC_SEED_ATTEMPTS",
    "DEFAULT_PROBABILITY_PRIOR_STRENGTH",
    "DEFAULT_SAMPLE_COUNT",
    "DEFAULT_SOFT_THREE_RUN_LAMBDA",
    "H8_ALL8_EDGE_LAMBDA",
    "H8_LEGACY_EDGE_LAMBDA",
    "H6BeliefSample",
    "H6BeliefSampler",
    "H6MCMCSample",
    "H6MCMCSampler",
    "H8MCMCSample",
    "H8MCMCSampler",
    "MineSample",
    "mine_probabilities",
    "smoothed_mine_probabilities",
]
