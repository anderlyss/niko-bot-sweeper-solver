import math
import random
from decimal import Decimal

import pytest

from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.simulator import (
    FirstClickMode,
    GeneratorConfig,
    GeneratorHypothesis,
    H6BeliefSample,
    H6BeliefSampler,
    H6MCMCSample,
    H6MCMCSampler,
    H8MCMCSample,
    H8MCMCSampler,
    RewardPayoutConfig,
    RoundState,
    generate_round,
    mine_probabilities,
    particle_quality,
    smoothed_mine_probabilities,
)
from niko_sweeper.simulator.belief import (
    DEFAULT_H8_MINE_PRIOR,
    _is_h5_valid,
    _is_h7_valid,
)
from niko_sweeper.simulator.generator import (
    _count_three_runs,
    _has_four_run,
    _has_three_adjacent_safe_cell,
)
from niko_sweeper.simulator.patterns import (
    count_mine_edges,
    has_four_run,
    has_three_adjacent_safe_cell,
    safe_component_count,
)

BET = Decimal("100")
REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("10"),
    bag_bet_fraction=Decimal("0.02"),
    diamond_multiplier=Decimal("1.18"),
    diamond_probability=0.1,
)
PRIOR = (0.5, 0.5)


def _neighbors(coord: CellCoord) -> tuple[CellCoord, ...]:
    result: list[CellCoord] = []
    for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < 4 and 0 <= row < 7:
            result.append(CellCoord(col=col, row=row))
    return tuple(result)


def _opened_board(first_click: CellCoord, seed: int) -> tuple[Board, frozenset[CellCoord]]:
    generated = generate_round(
        GeneratorConfig(hypothesis=GeneratorHypothesis.H6),
        first_click,
        random.Random(seed),
        diamond_probability=0.0,
    )
    state = RoundState(generated, REWARDS, BET, FirstClickMode.CLEAR_SET)
    return state.to_solver_board(), generated.clear_cells


def test_samples_respect_opened_numbers_and_clear_set() -> None:
    first_click = CellCoord(col=0, row=0)
    board, clear_cells = _opened_board(first_click, seed=3)
    opened = {cell.coord for cell in board.cells if cell.state is CellState.REVEALED}
    sampler = H6BeliefSampler(sample_count=10, max_attempts=2000, mine_prior=PRIOR)

    samples = sampler.sample(board, random.Random(7))

    assert samples
    assert len(samples) <= 10
    assert clear_cells <= opened
    for sample in samples:
        assert sample.first_click in opened
        assert sample.clear_cells <= opened
        assert sample.mines.isdisjoint(opened)
        for coord in opened:
            cell = board.get_cell(coord)
            actual = sum(neighbor in sample.mines for neighbor in _neighbors(coord))
            assert actual == cell.adjacent_mines
        assert sample.mine_count in (8, 9)
        assert len(sample.mines) == sample.mine_count


def test_sampler_is_deterministic_for_a_fixed_rng() -> None:
    board, _ = _opened_board(CellCoord(col=1, row=3), seed=11)
    sampler = H6BeliefSampler(sample_count=8, max_attempts=2000, mine_prior=PRIOR)

    first = sampler.sample(board, random.Random(123))
    second = sampler.sample(board, random.Random(123))

    assert first == second
    assert first


def test_seeded_sampler_is_deterministic_without_explicit_rng() -> None:
    board, _ = _opened_board(CellCoord(col=2, row=0), seed=5)
    sampler = H6BeliefSampler(sample_count=5, max_attempts=1000, mine_prior=PRIOR, seed=99)

    assert sampler.sample(board) == sampler.sample(board)


def test_sampler_returns_empty_when_visible_numbers_are_impossible() -> None:
    opened = {
        CellCoord(col=0, row=0),
        CellCoord(col=1, row=0),
        CellCoord(col=0, row=1),
    }
    cells = [
        Cell(
            coord=coord,
            state=CellState.REVEALED,
            adjacent_mines=4 if coord == CellCoord(col=0, row=0) else 0,
            reward=RewardType.MONEY_BAG,
        )
        if coord in opened
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in all_coords()
    ]
    board = Board(cells=tuple(cells))
    sampler = H6BeliefSampler(sample_count=5, max_attempts=300, mine_prior=PRIOR)

    assert sampler.sample(board, random.Random(0)) == ()


def test_mine_probabilities_are_sampled_frequencies() -> None:
    a = CellCoord(col=0, row=0)
    b = CellCoord(col=1, row=0)
    c = CellCoord(col=2, row=0)
    clear = frozenset({CellCoord(col=3, row=6)})
    filler = tuple(
        coord for coord in all_coords() if coord not in {a, b, c, CellCoord(col=3, row=6)}
    )[:7]
    samples = (
        H6BeliefSample(
            mines=frozenset({a, *filler}),
            mine_count=8,
            first_click=CellCoord(col=3, row=6),
            clear_cells=clear,
        ),
        H6BeliefSample(
            mines=frozenset({b, *filler}),
            mine_count=8,
            first_click=CellCoord(col=3, row=6),
            clear_cells=clear,
        ),
    )

    probabilities = mine_probabilities(samples, (a, b, c))

    assert probabilities[a] == pytest.approx(0.5)
    assert probabilities[b] == pytest.approx(0.5)
    assert probabilities[c] == pytest.approx(0.0)


def test_mine_probabilities_are_empty_without_samples() -> None:
    assert mine_probabilities((), (CellCoord(col=0, row=0),)) == {}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sample_count": 0}, "sample_count"),
        ({"max_attempts": 0}, "max_attempts"),
        ({"mine_prior": (0.0, 0.0)}, "positive"),
        ({"soft_three_run_lambda": -0.1}, "non-negative"),
        ({"soft_three_run_lambda": float("inf")}, "finite"),
    ],
)
def test_invalid_sampler_configuration_is_rejected(
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        H6BeliefSampler(**kwargs)  # type: ignore[arg-type]


def _h5_valid(mines: frozenset[CellCoord]) -> bool:
    return not _has_four_run(mines) and not _has_three_adjacent_safe_cell(mines)


def test_mcmc_samples_respect_visible_numbers_and_h5() -> None:
    board, _ = _opened_board(CellCoord(col=1, row=3), seed=11)
    opened = {cell.coord for cell in board.cells if cell.state is CellState.REVEALED}
    sampler = H6MCMCSampler(sample_count=80, burn_in=50, mine_prior=PRIOR, seed=5)

    samples = sampler.sample(board)

    assert samples
    for sample in samples:
        assert sample.mines.isdisjoint(opened)
        assert sample.mine_count in (8, 9)
        assert len(sample.mines) == sample.mine_count
        assert _h5_valid(sample.mines)
        for coord in opened:
            cell = board.get_cell(coord)
            actual = sum(neighbor in sample.mines for neighbor in _neighbors(coord))
            assert actual == cell.adjacent_mines


def test_mcmc_is_deterministic_for_seed_and_rng() -> None:
    board, _ = _opened_board(CellCoord(col=2, row=0), seed=5)
    sampler = H6MCMCSampler(sample_count=20, burn_in=20, mine_prior=PRIOR, seed=99)

    assert sampler.sample(board) == sampler.sample(board)
    first = sampler.sample(board, random.Random(123))
    second = sampler.sample(board, random.Random(123))
    assert first == second


def test_mcmc_soft_penalty_reduces_three_runs() -> None:
    opened = CellCoord(col=0, row=0)
    cells = [
        Cell(
            coord=coord,
            state=CellState.REVEALED,
            adjacent_mines=0,
            reward=RewardType.MONEY_BAG,
        )
        if coord == opened
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in all_coords()
    ]
    board = Board(cells=tuple(cells))
    unpenalized = H6MCMCSampler(
        sample_count=400,
        burn_in=150,
        mine_prior=PRIOR,
        soft_three_run_lambda=0.0,
        seed=0,
    ).sample(board)
    penalized = H6MCMCSampler(
        sample_count=400,
        burn_in=150,
        mine_prior=PRIOR,
        soft_three_run_lambda=5.0,
        seed=0,
    ).sample(board)

    mean_unpenalized = sum(_count_three_runs(sample.mines) for sample in unpenalized) / len(
        unpenalized
    )
    mean_penalized = sum(_count_three_runs(sample.mines) for sample in penalized) / len(penalized)

    assert mean_penalized < mean_unpenalized


def _calibration_board() -> tuple[
    Board, tuple[CellCoord, ...], frozenset[CellCoord], dict[CellCoord, float]
]:
    true_mines = frozenset(
        {
            CellCoord(col=0, row=0),
            CellCoord(col=2, row=0),
            CellCoord(col=1, row=2),
            CellCoord(col=3, row=2),
            CellCoord(col=0, row=4),
            CellCoord(col=2, row=4),
            CellCoord(col=1, row=6),
            CellCoord(col=3, row=6),
        }
    )
    true_hidden_mine = CellCoord(col=3, row=6)
    bombs = true_mines - {true_hidden_mine}
    opened = {
        CellCoord(col=1, row=0),
        CellCoord(col=3, row=0),
        CellCoord(col=0, row=1),
        CellCoord(col=2, row=1),
    }
    assert opened.isdisjoint(true_mines)

    cells: list[Cell] = []
    for coord in all_coords():
        if coord in bombs:
            cells.append(Cell(coord=coord, state=CellState.BOMB))
        elif coord in opened:
            number = sum(neighbor in true_mines for neighbor in _neighbors(coord))
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=number,
                    reward=RewardType.MONEY_BAG,
                )
            )
        else:
            cells.append(Cell(coord=coord, state=CellState.HIDDEN))
    board = Board(cells=tuple(cells))
    hidden = tuple(
        coord for coord in all_coords() if board.get_cell(coord).state is CellState.HIDDEN
    )

    weights: dict[CellCoord, float] = {}
    for candidate in hidden:
        mines = bombs | {candidate}
        if not _h5_valid(mines):
            continue
        if any(
            sum(neighbor in mines for neighbor in _neighbors(coord))
            != board.get_cell(coord).adjacent_mines
            for coord in opened
        ):
            continue
        weights[candidate] = math.exp(-1.0 * _count_three_runs(mines))
    total_weight = sum(weights.values())
    expected = {coord: weights.get(coord, 0.0) / total_weight for coord in hidden}
    return board, hidden, bombs, expected


def test_mcmc_calibrates_against_bruteforce_on_a_one_mine_board() -> None:
    board, hidden, _bombs, expected = _calibration_board()
    sampler = H6MCMCSampler(
        sample_count=3000,
        burn_in=500,
        mine_prior=(1.0, 0.0),
        soft_three_run_lambda=1.0,
        seed=0,
    )

    samples = sampler.sample(board)
    probabilities = mine_probabilities(samples, hidden)

    assert len(samples) == 3000
    assert sum(expected.values()) == pytest.approx(1.0)
    for coord in hidden:
        assert probabilities[coord] == pytest.approx(expected[coord], abs=0.03)


def test_mcmc_thinning_and_chains_return_requested_samples() -> None:
    board, _ = _opened_board(CellCoord(col=1, row=3), seed=11)
    sampler = H6MCMCSampler(
        sample_count=20,
        burn_in=10,
        thinning=5,
        chains=2,
        mine_prior=PRIOR,
        seed=7,
    )

    samples = sampler.sample(board)
    quality = particle_quality(
        samples, tuple(c.coord for c in board.cells if c.state is CellState.HIDDEN)
    )

    assert len(samples) == 20
    assert quality.samples == 20
    assert quality.unique_mine_sets >= 1
    assert 0.0 < quality.effective_sample_size <= 20.0


def test_mcmc_returns_empty_for_an_impossible_visible_number() -> None:
    opened = {
        CellCoord(col=0, row=0),
        CellCoord(col=1, row=0),
        CellCoord(col=0, row=1),
    }
    cells = [
        Cell(
            coord=coord,
            state=CellState.REVEALED,
            adjacent_mines=4 if coord == CellCoord(col=0, row=0) else 0,
            reward=RewardType.MONEY_BAG,
        )
        if coord in opened
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in all_coords()
    ]
    board = Board(cells=tuple(cells))
    sampler = H6MCMCSampler(sample_count=5, burn_in=5, seed=0, max_seed_attempts=10)

    assert sampler.sample(board) == ()


def test_smoothed_probabilities_do_not_force_zero_frequency_to_zero() -> None:
    a = CellCoord(col=0, row=0)
    b = CellCoord(col=1, row=0)
    filler = tuple(coord for coord in all_coords() if coord not in {a, b})[:8]
    samples = (
        H6MCMCSample(mines=frozenset(filler), mine_count=8),
        H6MCMCSample(mines=frozenset({*filler[:7], b}), mine_count=8),
    )

    raw = mine_probabilities(samples, (a, b))
    smoothed = smoothed_mine_probabilities(samples, (a, b), prior_strength=4.0)

    assert raw[a] == 0.0
    assert smoothed[a] > 0.0
    assert smoothed[b] > 0.0
    assert smoothed[b] > smoothed[a]


def test_mcmc_sample_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="mine_count"):
        H6MCMCSample(mines=frozenset({CellCoord(col=0, row=0)}), mine_count=9)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sample_count": 0}, "sample_count"),
        ({"burn_in": -1}, "burn_in"),
        ({"thinning": 0}, "thinning"),
        ({"chains": 0}, "chains"),
        ({"max_seed_attempts": 0}, "max_seed_attempts"),
        ({"mine_prior": (0.0, 0.0)}, "positive"),
        ({"soft_three_run_lambda": -0.1}, "non-negative"),
    ],
)
def test_invalid_mcmc_configuration_is_rejected(
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        H6MCMCSampler(**kwargs)  # type: ignore[arg-type]


def _opened_board_h8(first_click: CellCoord, seed: int) -> tuple[Board, frozenset[CellCoord]]:
    generated = generate_round(
        GeneratorConfig(hypothesis=GeneratorHypothesis.H8, mine_prior=(1.0, 0.0)),
        first_click,
        random.Random(seed),
        diamond_probability=0.0,
    )
    state = RoundState(generated, REWARDS, BET, FirstClickMode.CLEAR_SET)
    opened = frozenset(coord for coord in all_coords() if coord not in state.hidden_cells)
    return state.to_solver_board(), opened


def test_h8_mcmc_samples_respect_visible_numbers_and_are_h7() -> None:
    board, opened = _opened_board_h8(CellCoord(col=3, row=3), seed=11)
    sampler = H8MCMCSampler(
        sample_count=80,
        burn_in=50,
        thinning=1,
        chains=2,
        mine_prior=(1.0, 0.0),
        seed=5,
    )

    samples = sampler.sample(board)

    assert samples
    for sample in samples:
        assert sample.mines.isdisjoint(opened)
        assert sample.mine_count == 8
        assert len(sample.mines) == 8
        assert safe_component_count(sample.mines) == 1
        assert _is_h7_valid(sample.mines)
        for coord in opened:
            cell = board.get_cell(coord)
            actual = sum(neighbor in sample.mines for neighbor in _neighbors(coord))
            assert actual == cell.adjacent_mines


def test_h8_mcmc_includes_known_bombs() -> None:
    generated = generate_round(
        GeneratorConfig(hypothesis=GeneratorHypothesis.H8, mine_prior=(1.0, 0.0)),
        CellCoord(col=3, row=3),
        random.Random(21),
        diamond_probability=0.0,
    )
    state = RoundState(generated, REWARDS, BET, FirstClickMode.CLEAR_SET)
    opened = frozenset(coord for coord in all_coords() if coord not in state.hidden_cells)
    bombs = frozenset(list(generated.mines)[:3])
    cells: list[Cell] = []
    for coord in all_coords():
        if coord in bombs:
            cells.append(Cell(coord=coord, state=CellState.BOMB))
        elif coord in opened:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=sum(
                        neighbor in generated.mines for neighbor in _neighbors(coord)
                    ),
                    reward=RewardType.MONEY_BAG,
                )
            )
        else:
            cells.append(Cell(coord=coord, state=CellState.HIDDEN))
    board = Board(cells=tuple(cells))

    samples = H8MCMCSampler(
        sample_count=20,
        burn_in=10,
        mine_prior=(1.0, 0.0),
        seed=3,
    ).sample(board)

    assert samples
    for sample in samples:
        assert bombs <= sample.mines
        assert sample.mine_count == 8


def test_h8_mcmc_is_deterministic_for_seed_and_rng() -> None:
    board, _ = _opened_board_h8(CellCoord(col=2, row=0), seed=5)
    sampler = H8MCMCSampler(
        sample_count=20,
        burn_in=20,
        seed=99,
    )

    assert sampler.sample(board) == sampler.sample(board)
    assert sampler.sample(board, random.Random(123)) == sampler.sample(board, random.Random(123))


def test_h8_mcmc_soft_edge_penalty_reduces_edges() -> None:
    opened = CellCoord(col=0, row=0)
    cells = [
        Cell(
            coord=coord,
            state=CellState.REVEALED,
            adjacent_mines=0,
            reward=RewardType.MONEY_BAG,
        )
        if coord == opened
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in all_coords()
    ]
    board = Board(cells=tuple(cells))
    unpenalized = H8MCMCSampler(
        sample_count=400,
        burn_in=150,
        soft_mine_edge_lambda=0.0,
        seed=0,
    ).sample(board)
    penalized = H8MCMCSampler(
        sample_count=400,
        burn_in=150,
        soft_mine_edge_lambda=5.0,
        seed=0,
    ).sample(board)

    mean_unpenalized = sum(count_mine_edges(sample.mines) for sample in unpenalized) / len(
        unpenalized
    )
    mean_penalized = sum(count_mine_edges(sample.mines) for sample in penalized) / len(penalized)

    assert all(safe_component_count(sample.mines) == 1 for sample in unpenalized + penalized)
    assert mean_penalized < mean_unpenalized


def test_h8_validity_allows_three_adjacent_safe_cells_and_four_runs() -> None:
    coords = all_coords()
    rng = random.Random(0)
    candidate: frozenset[CellCoord] | None = None
    for _ in range(20_000):
        mines = frozenset(rng.sample(coords, 8))
        if _is_h7_valid(mines) and has_four_run(mines) and has_three_adjacent_safe_cell(mines):
            candidate = mines
            break

    assert candidate is not None
    assert not _is_h5_valid(candidate)


def test_h8_mcmc_returns_empty_for_an_impossible_visible_number() -> None:
    opened = {
        CellCoord(col=0, row=0),
        CellCoord(col=1, row=0),
        CellCoord(col=0, row=1),
    }
    cells = [
        Cell(
            coord=coord,
            state=CellState.REVEALED,
            adjacent_mines=4 if coord == CellCoord(col=0, row=0) else 0,
            reward=RewardType.MONEY_BAG,
        )
        if coord in opened
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in all_coords()
    ]
    board = Board(cells=tuple(cells))
    sampler = H8MCMCSampler(sample_count=5, burn_in=5, seed=0, max_seed_attempts=10)

    assert sampler.sample(board) == ()


def test_h8_mcmc_returns_empty_when_no_h7_seed_exists() -> None:
    bombs = frozenset(CellCoord(col=col, row=3) for col in range(4))
    cells = [
        Cell(coord=coord, state=CellState.BOMB)
        if coord in bombs
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in all_coords()
    ]
    board = Board(cells=tuple(cells))
    sampler = H8MCMCSampler(
        sample_count=5,
        burn_in=5,
        seed=0,
        max_seed_attempts=5,
    )

    assert sampler.sample(board) == ()


def test_h8_mcmc_sample_accepts_mixed_totals_and_rejects_other_counts() -> None:
    eight = frozenset(list(all_coords())[:8])
    assert H8MCMCSample(mines=eight, mine_count=8).mine_count == 8
    nine = frozenset(list(all_coords())[:9])
    assert H8MCMCSample(mines=nine, mine_count=9).mine_count == 9
    with pytest.raises(ValueError, match="mine_count"):
        H8MCMCSample(mines=frozenset({CellCoord(col=0, row=0)}), mine_count=7)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sample_count": 0}, "sample_count"),
        ({"burn_in": -1}, "burn_in"),
        ({"thinning": 0}, "thinning"),
        ({"chains": 0}, "chains"),
        ({"max_seed_attempts": 0}, "max_seed_attempts"),
        ({"soft_mine_edge_lambda": -0.1}, "non-negative"),
        ({"soft_mine_edge_lambda": float("inf")}, "finite"),
    ],
)
def test_invalid_h8_mcmc_configuration_is_rejected(
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        H8MCMCSampler(**kwargs)  # type: ignore[arg-type]


def _one_corner_zero_board() -> Board:
    """Return a sparse visible board that leaves both 8- and 9-mine totals feasible."""
    opened = CellCoord(col=0, row=0)
    cells = [
        Cell(
            coord=coord,
            state=CellState.REVEALED,
            adjacent_mines=0,
            reward=RewardType.MONEY_BAG,
        )
        if coord == opened
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in all_coords()
    ]
    return Board(cells=tuple(cells))


def test_h8_default_prior_is_the_2026_12_11_mixed_refit() -> None:
    assert DEFAULT_H8_MINE_PRIOR == (49 / 83, 34 / 83)


def test_h8_mcmc_mixed_prior_samples_both_totals_and_stays_h7() -> None:
    board = _one_corner_zero_board()
    sampler = H8MCMCSampler(
        sample_count=200,
        burn_in=20,
        chains=2,
        mine_prior=(0.5, 0.5),
        seed=1,
    )

    samples = sampler.sample(board)

    assert samples
    assert {sample.mine_count for sample in samples} == {8, 9}
    for sample in samples:
        assert len(sample.mines) == sample.mine_count
        assert sample.mines.isdisjoint({CellCoord(col=0, row=0)})
        assert safe_component_count(sample.mines) == 1


def test_h8_mcmc_prior_controls_the_total_mixture() -> None:
    board = _one_corner_zero_board()

    eights = H8MCMCSampler(
        sample_count=60,
        burn_in=10,
        mine_prior=(1.0, 0.0),
        seed=2,
    ).sample(board)
    nines = H8MCMCSampler(
        sample_count=60,
        burn_in=10,
        mine_prior=(0.0, 1.0),
        seed=2,
    ).sample(board)
    mixed = H8MCMCSampler(
        sample_count=200,
        burn_in=10,
        chains=2,
        mine_prior=(0.625, 0.375),
        seed=2,
    ).sample(board)

    assert eights and all(sample.mine_count == 8 for sample in eights)
    assert nines and all(sample.mine_count == 9 for sample in nines)
    counts = {total: sum(s.mine_count == total for s in mixed) for total in (8, 9)}
    assert counts[8] > 0 and counts[9] > 0
    assert counts[8] > counts[9]


def test_h8_mcmc_mixed_prior_is_deterministic() -> None:
    board = _one_corner_zero_board()
    sampler = H8MCMCSampler(
        sample_count=20,
        burn_in=10,
        chains=2,
        mine_prior=(0.5, 0.5),
        seed=11,
    )

    assert sampler.sample(board) == sampler.sample(board)
