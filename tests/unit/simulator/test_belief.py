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
    RewardPayoutConfig,
    RoundState,
    generate_round,
    mine_probabilities,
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
