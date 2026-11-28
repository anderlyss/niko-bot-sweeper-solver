import itertools
import random
from decimal import Decimal
from math import comb
from time import perf_counter

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.solver import (
    MonteCarloConfig,
    RewardModel,
    SolveBudgetExceededError,
    SolveRequest,
    UnsatisfiableBoardError,
    solve,
)

COORDS = tuple(all_coords())


def _neighbours(coord: CellCoord) -> tuple[CellCoord, ...]:
    result: list[CellCoord] = []
    for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        col, row = coord.col + dcol, coord.row + drow
        if 0 <= col < 4 and 0 <= row < 7:
            result.append(CellCoord(col=col, row=row))
    return tuple(result)


def _make_board(
    mines: set[CellCoord],
    revealed: set[CellCoord] | None = None,
    bombs: set[CellCoord] | None = None,
    post_loss: set[CellCoord] | None = None,
    numbers: dict[CellCoord, int] | None = None,
) -> Board:
    revealed = set() if revealed is None else revealed
    bombs = set() if bombs is None else bombs
    post_loss = set() if post_loss is None else post_loss
    overrides = {} if numbers is None else numbers
    cells: list[Cell] = []

    for coord in COORDS:
        if coord in bombs:
            cells.append(Cell(coord=coord, state=CellState.BOMB))
        elif coord in revealed or coord in post_loss:
            state = CellState.REVEALED if coord in revealed else CellState.POST_LOSS
            number = overrides.get(coord)
            if number is None:
                number = sum(neighbour in mines for neighbour in _neighbours(coord))
            cells.append(
                Cell(
                    coord=coord,
                    state=state,
                    adjacent_mines=number,
                    reward=RewardType.MONEY_BAG,
                )
            )
        else:
            cells.append(Cell(coord=coord, state=CellState.HIDDEN))
    return Board(cells=tuple(cells))


def _brute_force(
    board: Board,
    mine_count: int | None = None,
    prior: tuple[float, float] = (0.5, 0.5),
) -> tuple[dict[CellCoord, float], int, tuple[int, ...]]:
    hidden = [cell.coord for cell in board.cells if cell.state is CellState.HIDDEN]
    bombs = [cell.coord for cell in board.cells if cell.state is CellState.BOMB]
    known_safe = [
        cell for cell in board.cells if cell.state in (CellState.REVEALED, CellState.POST_LOSS)
    ]
    candidates = [(mine_count, 1.0)] if mine_count is not None else [(8, prior[0]), (9, prior[1])]

    weighted_counts = dict.fromkeys(hidden, 0.0)
    weighted_total = 0.0
    solution_count = 0
    feasible: list[int] = []

    for total, weight in candidates:
        target = total - len(bombs)
        if target < 0 or target > len(hidden):
            continue
        count = 0
        counts = dict.fromkeys(hidden, 0)
        for subset in itertools.combinations(hidden, target):
            mine_set = set(bombs) | set(subset)
            consistent = all(
                sum(neighbour in mine_set for neighbour in _neighbours(cell.coord))
                == cell.adjacent_mines
                for cell in known_safe
            )
            if not consistent:
                continue
            count += 1
            for coord in subset:
                counts[coord] += 1
        if count == 0:
            continue
        feasible.append(total)
        solution_count += count
        if weight > 0.0:
            weighted_total += weight * count
            for coord in hidden:
                weighted_counts[coord] += weight * counts[coord]

    probabilities = {
        coord: (weighted_counts[coord] / weighted_total if weighted_total > 0.0 else 0.0)
        for coord in hidden
    }
    return probabilities, solution_count, tuple(sorted(feasible))


def _assert_matches_brute_force(
    board: Board,
    result: object,
    mine_count: int | None,
    prior: tuple[float, float] = (0.5, 0.5),
) -> None:
    expected, solution_count, feasible = _brute_force(board, mine_count, prior)
    assert result.probabilities.keys() == expected.keys()
    assert result.solution_count == solution_count
    assert result.feasible_mine_counts == feasible
    for coord, probability in expected.items():
        assert abs(result.probabilities[coord] - probability) < 1e-9


def _fallback_board() -> Board:
    first_revealed = CellCoord(col=0, row=0)
    second_revealed = CellCoord(col=1, row=1)
    mines = {
        CellCoord(col=1, row=0),
        CellCoord(col=0, row=5),
        CellCoord(col=1, row=5),
        CellCoord(col=2, row=5),
        CellCoord(col=3, row=5),
        CellCoord(col=0, row=6),
        CellCoord(col=1, row=6),
        CellCoord(col=2, row=6),
    }
    return _make_board(mines, revealed={first_revealed, second_revealed})


def _random_board(rng: random.Random, total: int) -> Board:
    mines = set(rng.sample(COORDS, total))
    non_mines = [coord for coord in COORDS if coord not in mines]
    ordered_mines = sorted(mines, key=lambda coord: coord.index)
    bomb_count = rng.randint(0, min(3, total))
    bombs = set(rng.sample(ordered_mines, bomb_count))
    minimum_revealed = max(0, 16 - bomb_count)
    revealed = set(rng.sample(non_mines, rng.randint(minimum_revealed, len(non_mines))))
    post_loss = set(
        rng.sample(
            sorted(revealed, key=lambda coord: coord.index),
            rng.randint(0, len(revealed)),
        )
    )
    return _make_board(mines, revealed - post_loss, bombs, post_loss)


def test_reward_model_mean_safe_reward_uses_decimal_mixture() -> None:
    model = RewardModel(
        mean_bag=Decimal("10"),
        mean_diamond=Decimal("20"),
        diamond_probability=0.5,
    )
    assert model.mean_safe_reward == Decimal("15")


def test_expected_reward_for_half_safe_cell() -> None:
    corner = CellCoord(col=0, row=0)
    board = _make_board(set(), revealed={corner}, numbers={corner: 1})
    model = RewardModel(
        mean_bag=Decimal("10"),
        mean_diamond=Decimal("20"),
        diamond_probability=0.5,
    )

    result = solve(SolveRequest(board=board, mine_count=9, reward_model=model))

    first = CellCoord(col=1, row=0)
    second = CellCoord(col=0, row=1)
    assert result.probabilities[first] == pytest.approx(0.5)
    assert result.probabilities[second] == pytest.approx(0.5)
    assert result.expected_rewards[first] == Decimal("7.5")
    assert result.expected_rewards[second] == Decimal("7.5")


def test_zero_neighbour_forces_safe_and_leaves_free_cells() -> None:
    corner = CellCoord(col=0, row=0)
    board = _make_board(set(), revealed={corner})

    result = solve(SolveRequest(board=board, mine_count=8))

    forced_safe = {CellCoord(col=1, row=0), CellCoord(col=0, row=1)}
    assert set(result.safe_cells) == forced_safe
    assert result.safe_cells == sorted(forced_safe, key=lambda coord: coord.index)
    assert result.solution_count == comb(25, 8)
    assert result.feasible_mine_counts == (8,)
    assert result.mine_count_used == 8
    assert result.method == "exact"
    for coord, probability in result.probabilities.items():
        expected = 0.0 if coord in forced_safe else 8 / 25
        assert probability == pytest.approx(expected)


def test_saturated_four_forces_mines() -> None:
    centre = CellCoord(col=1, row=3)
    board = _make_board(set(), revealed={centre}, numbers={centre: 4})

    result = solve(SolveRequest(board=board, mine_count=8))

    forced_mines = set(_neighbours(centre))
    assert set(result.mine_cells) == forced_mines
    assert result.mine_cells == sorted(forced_mines, key=lambda coord: coord.index)
    assert result.solution_count == comb(23, 4)
    for coord in forced_mines:
        assert result.probabilities[coord] == 1.0
    for coord, probability in result.probabilities.items():
        if coord not in forced_mines:
            assert probability == pytest.approx(4 / 23)


def test_overlapping_subset_forces_difference_safe() -> None:
    first_revealed = CellCoord(col=0, row=0)
    second_revealed = CellCoord(col=1, row=1)
    forced_mine = CellCoord(col=1, row=0)
    other_first = CellCoord(col=0, row=1)
    difference = {CellCoord(col=2, row=1), CellCoord(col=1, row=2)}
    mines = {forced_mine} | {
        CellCoord(col=col, row=row)
        for col, row in ((0, 5), (1, 5), (2, 5), (3, 5), (0, 6), (1, 6), (2, 6))
    }
    board = _make_board(mines, revealed={first_revealed, second_revealed})

    result = solve(SolveRequest(board=board, mine_count=8))

    assert set(result.safe_cells) == difference
    assert result.probabilities[forced_mine] == pytest.approx(0.5)
    assert result.probabilities[other_first] == pytest.approx(0.5)
    assert result.solution_count == 2 * comb(22, 7)


def test_disconnected_components_are_independent() -> None:
    first_revealed = CellCoord(col=0, row=0)
    second_revealed = CellCoord(col=3, row=6)
    first_mine = CellCoord(col=1, row=0)
    second_mine = CellCoord(col=2, row=6)
    extra_mines = {
        CellCoord(col=col, row=row) for col, row in ((0, 2), (1, 2), (2, 2), (3, 2), (0, 3), (1, 3))
    }
    board = _make_board(
        {first_mine, second_mine} | extra_mines,
        revealed={first_revealed, second_revealed},
    )

    result = solve(SolveRequest(board=board, mine_count=8))

    constrained = {
        CellCoord(col=1, row=0),
        CellCoord(col=0, row=1),
        CellCoord(col=2, row=6),
        CellCoord(col=3, row=5),
    }
    for coord in constrained:
        assert result.probabilities[coord] == pytest.approx(0.5)
    assert result.solution_count == 4 * comb(22, 6)


def test_all_hidden_prior_weighting_and_free_cells() -> None:
    board = _make_board(set())
    prior = (0.5, 0.5)

    result = solve(SolveRequest(board=board, mine_prior=prior))

    expected_probability = (prior[0] * comb(27, 7) + prior[1] * comb(27, 8)) / (
        prior[0] * comb(28, 8) + prior[1] * comb(28, 9)
    )
    assert result.solution_count == comb(28, 8) + comb(28, 9)
    assert result.feasible_mine_counts == (8, 9)
    assert result.mine_count_used is None
    for probability in result.probabilities.values():
        assert probability == pytest.approx(expected_probability, abs=1e-12)


def test_zero_prior_candidate_does_not_affect_probabilities() -> None:
    board = _make_board(set())

    result = solve(SolveRequest(board=board, mine_prior=(1.0, 0.0)))

    assert result.feasible_mine_counts == (8, 9)
    assert result.solution_count == comb(28, 8) + comb(28, 9)
    for probability in result.probabilities.values():
        assert probability == pytest.approx(8 / 28)


def test_known_bombs_count_toward_the_round_total() -> None:
    revealed = CellCoord(col=0, row=0)
    bombs = {
        CellCoord(col=0, row=5),
        CellCoord(col=0, row=6),
        CellCoord(col=1, row=6),
    }
    extra_mines = {
        CellCoord(col=1, row=5),
        CellCoord(col=2, row=5),
        CellCoord(col=3, row=5),
        CellCoord(col=2, row=6),
        CellCoord(col=3, row=6),
    }
    board = _make_board(bombs | extra_mines, revealed={revealed}, bombs=bombs)

    result = solve(SolveRequest(board=board, mine_count=8))

    assert set(result.mine_cells) == bombs
    assert bombs.isdisjoint(result.probabilities)
    assert result.solution_count == comb(22, 5)
    for coord, probability in result.probabilities.items():
        expected = 0.0 if coord in (CellCoord(col=1, row=0), CellCoord(col=0, row=1)) else 5 / 22
        assert probability == pytest.approx(expected)
    _assert_matches_brute_force(board, result, 8)


def test_post_loss_cell_is_a_known_safe_constraint() -> None:
    corner = CellCoord(col=0, row=0)
    board = _make_board(set(), post_loss={corner}, numbers={corner: 1})

    result = solve(SolveRequest(board=board, mine_count=9))

    first = CellCoord(col=1, row=0)
    second = CellCoord(col=0, row=1)
    assert result.probabilities[first] == pytest.approx(0.5)
    assert result.probabilities[second] == pytest.approx(0.5)


def test_unsatisfiable_number_raises() -> None:
    corner = CellCoord(col=0, row=0)
    board = _make_board(set(), revealed={corner}, numbers={corner: 4})

    with pytest.raises(UnsatisfiableBoardError):
        solve(SolveRequest(board=board, mine_count=8))


def test_too_few_mines_for_known_bombs_raises() -> None:
    bombs = set(COORDS[:9])
    board = _make_board(bombs, bombs=bombs)

    with pytest.raises(UnsatisfiableBoardError):
        solve(SolveRequest(board=board, mine_count=8))


@pytest.mark.parametrize("mine_count", [0, 7, 10, 28])
def test_invalid_mine_count_is_rejected(mine_count: int) -> None:
    with pytest.raises(ValidationError, match="mine_count must be 8 or 9"):
        SolveRequest(board=_make_board(set()), mine_count=mine_count)


def test_random_boards_match_brute_force() -> None:
    rng = random.Random(20261128)
    for _ in range(30):
        total = rng.choice([8, 9])
        board = _random_board(rng, total)
        result = solve(SolveRequest(board=board, mine_count=total))
        _assert_matches_brute_force(board, result, total)


def test_random_unknown_count_matches_weighted_brute_force() -> None:
    rng = random.Random(99)
    prior = (0.3, 0.7)
    for _ in range(15):
        board = _random_board(rng, rng.choice([8, 9]))
        result = solve(SolveRequest(board=board, mine_prior=prior))
        _assert_matches_brute_force(board, result, None, prior)


def test_result_is_deterministic() -> None:
    first_revealed = CellCoord(col=0, row=0)
    second_revealed = CellCoord(col=1, row=1)
    mines = {
        CellCoord(col=1, row=0),
        CellCoord(col=0, row=5),
        CellCoord(col=1, row=5),
        CellCoord(col=2, row=5),
        CellCoord(col=3, row=5),
        CellCoord(col=0, row=6),
        CellCoord(col=1, row=6),
        CellCoord(col=2, row=6),
    }
    board = _make_board(mines, revealed={first_revealed, second_revealed})
    request = SolveRequest(board=board, mine_count=8)

    first = solve(request)
    second = solve(request)

    assert first.probabilities == second.probabilities
    assert first.safe_cells == second.safe_cells
    assert first.mine_cells == second.mine_cells
    assert first.best_click == second.best_click
    assert first.best_click_survival == second.best_click_survival
    assert first.solution_count == second.solution_count
    assert first.feasible_mine_counts == second.feasible_mine_counts


def test_monte_carlo_fallback_is_labelled_and_seeded() -> None:
    board = _fallback_board()
    config = MonteCarloConfig(max_exact_nodes=1, samples=4000, seed=7)
    request = SolveRequest(board=board, mine_count=8, monte_carlo=config)

    exact = solve(SolveRequest(board=board, mine_count=8))
    approximate = solve(request)
    repeated = solve(request)

    assert approximate.method == "monte_carlo"
    assert approximate.seed == 7
    assert approximate.iterations > 0
    assert approximate.solution_count == approximate.iterations
    assert approximate.probabilities == repeated.probabilities
    for coord, probability in approximate.probabilities.items():
        assert 0.0 <= probability <= 1.0
        assert probability == pytest.approx(exact.probabilities[coord], abs=0.05)
    forced_safe = {CellCoord(col=2, row=1), CellCoord(col=1, row=2)}
    assert forced_safe <= set(approximate.safe_cells)


def test_monte_carlo_default_seed_is_reproducible() -> None:
    board = _fallback_board()
    config = MonteCarloConfig(max_exact_nodes=1, samples=500)
    request = SolveRequest(board=board, mine_count=8, monte_carlo=config)

    first = solve(request)
    second = solve(request)

    assert first.method == "monte_carlo"
    assert first.seed == 0
    assert first.probabilities == second.probabilities


def test_monte_carlo_sampling_failure_raises_budget_error() -> None:
    board = _fallback_board()
    config = MonteCarloConfig(max_exact_nodes=1, samples=10, seed=0, max_sample_nodes=1)

    with pytest.raises(SolveBudgetExceededError):
        solve(SolveRequest(board=board, mine_count=8, monte_carlo=config))


def _consistent_board_strategy() -> st.SearchStrategy[tuple[Board, int, set[CellCoord]]]:
    @st.composite
    def build(draw: st.DrawFn) -> tuple[Board, int, set[CellCoord]]:
        total = draw(st.sampled_from([8, 9]))
        mine_coords = draw(st.sets(st.sampled_from(COORDS), min_size=total, max_size=total))
        non_mines = [coord for coord in COORDS if coord not in mine_coords]
        bomb_count = draw(st.integers(min_value=0, max_value=min(3, total)))
        ordered_mines = sorted(mine_coords, key=lambda coord: coord.index)
        bombs = set(
            draw(
                st.lists(
                    st.sampled_from(ordered_mines),
                    min_size=bomb_count,
                    max_size=bomb_count,
                    unique=True,
                )
            )
        )
        minimum_revealed = max(0, 16 - bomb_count)
        reveal_count = draw(st.integers(min_value=minimum_revealed, max_value=len(non_mines)))
        revealed = set(
            draw(
                st.lists(
                    st.sampled_from(non_mines),
                    min_size=reveal_count,
                    max_size=reveal_count,
                    unique=True,
                )
            )
        )
        return _make_board(mine_coords, revealed, bombs), total, set(mine_coords)

    return build()


@given(_consistent_board_strategy())
@settings(max_examples=40, deadline=None)
def test_property_matches_brute_force(data: tuple[Board, int, set[CellCoord]]) -> None:
    board, total, mine_coords = data
    result = solve(SolveRequest(board=board, mine_count=total))

    _assert_matches_brute_force(board, result, total)
    for probability in result.probabilities.values():
        assert 0.0 <= probability <= 1.0
    for coord in mine_coords:
        if board.get_cell(coord).state is CellState.HIDDEN:
            assert result.probabilities[coord] > 0.0
            assert coord not in result.safe_cells


@given(_consistent_board_strategy())
@settings(max_examples=20, deadline=None)
def test_property_unknown_total_matches_weighted_brute_force(
    data: tuple[Board, int, set[CellCoord]],
) -> None:
    board, _, _ = data
    prior = (0.4, 0.6)

    result = solve(SolveRequest(board=board, mine_prior=prior))

    _assert_matches_brute_force(board, result, None, prior)


@pytest.mark.slow
def test_typical_solve_is_under_200ms() -> None:
    rng = random.Random(2026)
    mines = set(rng.sample(COORDS, 8))
    non_mines = [coord for coord in COORDS if coord not in mines]
    revealed = set(rng.sample(non_mines, 10))
    board = _make_board(mines, revealed)

    started = perf_counter()
    result = solve(SolveRequest(board=board, mine_count=8))
    elapsed_ms = (perf_counter() - started) * 1000.0

    assert result.method == "exact"
    assert elapsed_ms < 200.0
