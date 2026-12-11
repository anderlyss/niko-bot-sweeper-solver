import random

import pytest
from pydantic import ValidationError

from niko_sweeper.domain.board import BOARD_COLS, BOARD_ROWS, CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.simulator import (
    GeneratorConfig,
    GeneratorHypothesis,
    generate_round,
)
from niko_sweeper.simulator.belief import (
    DEFAULT_H8_EDGE_LAMBDA,
    H8_ALL8_EDGE_LAMBDA,
    H8_LEGACY_EDGE_LAMBDA,
)

FIRST_CLICKS = (
    CellCoord(col=0, row=0),
    CellCoord(col=2, row=0),
    CellCoord(col=1, row=3),
)


def has_four_run(mines: frozenset[CellCoord]) -> bool:
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS - 3):
            if all(CellCoord(col=col + step, row=row) in mines for step in range(4)):
                return True
    for col in range(BOARD_COLS):
        for row in range(BOARD_ROWS - 3):
            if all(CellCoord(col=col, row=row + step) in mines for step in range(4)):
                return True
    return False


def count_three_runs(mines: frozenset[CellCoord]) -> int:
    count = 0
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS - 2):
            count += all(CellCoord(col=col + step, row=row) in mines for step in range(3))
    for col in range(BOARD_COLS):
        for row in range(BOARD_ROWS - 2):
            count += all(CellCoord(col=col, row=row + step) in mines for step in range(3))
    return count


def has_three_adjacent_safe_cell(mines: frozenset[CellCoord]) -> bool:
    for coord in all_coords():
        if coord in mines:
            continue
        adjacent = 0
        for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            col = coord.col + dcol
            row = coord.row + drow
            if 0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS:
                adjacent += CellCoord(col=col, row=row) in mines
        if adjacent >= 3:
            return True
    return False


@pytest.mark.parametrize("hypothesis", list(GeneratorHypothesis))
@pytest.mark.parametrize("first_click", FIRST_CLICKS)
def test_generator_invariants(
    hypothesis: GeneratorHypothesis,
    first_click: CellCoord,
) -> None:
    config = GeneratorConfig(hypothesis=hypothesis)
    for seed in range(25):
        generated = generate_round(
            config,
            first_click,
            random.Random(seed),
            diamond_probability=0.2,
        )

        assert generated.mine_count in (8, 9)
        assert len(generated.mines) == generated.mine_count
        assert len(generated.clear_cells) == 3
        assert generated.first_click == first_click
        assert first_click in generated.clear_cells
        assert generated.clear_cells.isdisjoint(generated.mines)

        safe = set(all_coords()) - generated.mines
        assert set(generated.rewards) == safe
        assert generated.clear_cells <= set(generated.rewards)
        assert all(isinstance(reward, RewardType) for reward in generated.rewards.values())
        assert set(generated.rewards.values()) <= {
            RewardType.MONEY_BAG,
            RewardType.DIAMOND,
        }
        if hypothesis is GeneratorHypothesis.H4:
            assert not has_four_run(generated.mines)
        if hypothesis in (GeneratorHypothesis.H5, GeneratorHypothesis.H6):
            assert not has_four_run(generated.mines)
            assert not has_three_adjacent_safe_cell(generated.mines)


@pytest.mark.parametrize("first_click", FIRST_CLICKS)
def test_h5_never_has_four_run_or_three_adjacent_safe_cell(first_click: CellCoord) -> None:
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H5)
    for seed in range(40):
        generated = generate_round(config, first_click, random.Random(seed))

        assert generated.mine_count in (8, 9)
        assert len(generated.mines) == generated.mine_count
        assert len(generated.clear_cells) == 3
        assert generated.first_click == first_click
        assert generated.clear_cells.isdisjoint(generated.mines)
        assert not has_four_run(generated.mines)
        assert not has_three_adjacent_safe_cell(generated.mines)


def test_h5_reuses_the_h2_clear_set() -> None:
    first_click = CellCoord(col=2, row=0)
    for seed in range(20):
        h2 = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H2),
            first_click,
            random.Random(seed),
        )
        h5 = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H5),
            first_click,
            random.Random(seed),
        )
        assert h2.clear_cells == h5.clear_cells
        for coord in h5.clear_cells - {first_click}:
            assert abs(coord.col - first_click.col) + abs(coord.row - first_click.row) == 1


@pytest.mark.parametrize("first_click", FIRST_CLICKS)
def test_h6_never_has_four_run_or_three_adjacent_safe_cell(first_click: CellCoord) -> None:
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H6)
    for seed in range(40):
        generated = generate_round(config, first_click, random.Random(seed))

        assert generated.mine_count in (8, 9)
        assert len(generated.mines) == generated.mine_count
        assert len(generated.clear_cells) == 3
        assert generated.first_click == first_click
        assert generated.clear_cells.isdisjoint(generated.mines)
        assert not has_four_run(generated.mines)
        assert not has_three_adjacent_safe_cell(generated.mines)


def test_h6_reuses_the_h2_clear_set() -> None:
    first_click = CellCoord(col=2, row=0)
    for seed in range(20):
        h2 = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H2),
            first_click,
            random.Random(seed),
        )
        h6 = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H6),
            first_click,
            random.Random(seed),
        )
        assert h2.clear_cells == h6.clear_cells
        for coord in h6.clear_cells - {first_click}:
            assert abs(coord.col - first_click.col) + abs(coord.row - first_click.row) == 1


def test_h6_is_deterministic_for_a_fixed_seed() -> None:
    first_click = CellCoord(col=1, row=3)
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H6)
    for seed in range(20):
        first = generate_round(config, first_click, random.Random(seed))
        second = generate_round(config, first_click, random.Random(seed))

        assert first == second


@pytest.mark.parametrize("first_click", FIRST_CLICKS)
def test_h6_lambda_zero_reproduces_h5(first_click: CellCoord) -> None:
    h5 = GeneratorConfig(hypothesis=GeneratorHypothesis.H5)
    h6 = GeneratorConfig(hypothesis=GeneratorHypothesis.H6, soft_three_run_lambda=0.0)
    for seed in range(25):
        expected = generate_round(h5, first_click, random.Random(seed), diamond_probability=0.2)
        actual = generate_round(h6, first_click, random.Random(seed), diamond_probability=0.2)

        assert actual == expected


def test_h6_positive_lambda_reduces_average_three_runs() -> None:
    first_click = CellCoord(col=1, row=3)
    unweighted = GeneratorConfig(
        hypothesis=GeneratorHypothesis.H6,
        soft_three_run_lambda=0.0,
    )
    weighted = GeneratorConfig(
        hypothesis=GeneratorHypothesis.H6,
        soft_three_run_lambda=1.0,
    )
    unweighted_runs = [
        count_three_runs(generate_round(unweighted, first_click, random.Random(seed)).mines)
        for seed in range(400)
    ]
    weighted_runs = [
        count_three_runs(generate_round(weighted, first_click, random.Random(seed)).mines)
        for seed in range(400)
    ]

    assert sum(weighted_runs) / len(weighted_runs) < sum(unweighted_runs) / len(unweighted_runs)


def test_h5_is_deterministic_for_a_fixed_seed() -> None:
    first_click = CellCoord(col=1, row=3)
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H5)
    for seed in range(20):
        first = generate_round(config, first_click, random.Random(seed))
        second = generate_round(config, first_click, random.Random(seed))

        assert first == second


@pytest.mark.parametrize("first_click", list(all_coords()))
def test_h4_never_has_a_four_run_from_any_first_click(first_click: CellCoord) -> None:
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H4)
    for seed in range(10):
        generated = generate_round(config, first_click, random.Random(seed))

        assert generated.mine_count in (8, 9)
        assert len(generated.clear_cells) == 3
        assert first_click in generated.clear_cells
        assert generated.clear_cells.isdisjoint(generated.mines)
        assert not has_four_run(generated.mines)


def test_h4_reuses_the_h2_clear_set() -> None:
    first_click = CellCoord(col=2, row=0)
    for seed in range(20):
        h2 = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H2),
            first_click,
            random.Random(seed),
        )
        h4 = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H4),
            first_click,
            random.Random(seed),
        )
        assert h2.clear_cells == h4.clear_cells
        for coord in h4.clear_cells - {first_click}:
            assert abs(coord.col - first_click.col) + abs(coord.row - first_click.row) == 1


def test_h1_can_still_produce_a_four_run() -> None:
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H1, mine_prior=(0.0, 1.0))
    first_click = CellCoord(col=0, row=0)
    for seed in range(2000):
        generated = generate_round(config, first_click, random.Random(seed))
        if has_four_run(generated.mines):
            return
    pytest.fail("H1 did not produce a four-in-a-row mine run in 2000 seeded boards")


def test_h2_clear_cells_are_orthogonal_neighbours() -> None:
    first_click = CellCoord(col=1, row=3)
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H2)
    for seed in range(30):
        generated = generate_round(config, first_click, random.Random(seed))
        for coord in generated.clear_cells - {first_click}:
            assert abs(coord.col - first_click.col) + abs(coord.row - first_click.row) == 1


def test_mine_count_follows_prior() -> None:
    first_click = CellCoord(col=0, row=0)
    eight = GeneratorConfig(mine_prior=(1.0, 0.0))
    nine = GeneratorConfig(mine_prior=(0.0, 1.0))
    for seed in range(20):
        assert generate_round(eight, first_click, random.Random(seed)).mine_count == 8
        assert generate_round(nine, first_click, random.Random(seed)).mine_count == 9


def test_reward_probability_endpoints() -> None:
    first_click = CellCoord(col=0, row=0)
    config = GeneratorConfig()
    bags = generate_round(config, first_click, random.Random(1), diamond_probability=0.0)
    diamonds = generate_round(config, first_click, random.Random(1), diamond_probability=1.0)

    assert set(bags.rewards.values()) == {RewardType.MONEY_BAG}
    assert set(diamonds.rewards.values()) == {RewardType.DIAMOND}


def test_invalid_soft_three_run_lambda_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GeneratorConfig(soft_three_run_lambda=-0.1)
    with pytest.raises(ValidationError):
        GeneratorConfig(soft_three_run_lambda=float("inf"))
    with pytest.raises(ValidationError):
        GeneratorConfig(soft_three_run_lambda=float("nan"))


def test_invalid_prior_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GeneratorConfig(mine_prior=(0.0, 0.0))
    with pytest.raises(ValidationError):
        GeneratorConfig(mine_prior=(1.2, -0.2))


def test_first_click_outside_board_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside the board"):
        generate_round(
            GeneratorConfig(),
            CellCoord(col=4, row=0),
            random.Random(0),
        )


def test_invalid_diamond_probability_is_rejected() -> None:
    with pytest.raises(ValueError, match="diamond_probability"):
        generate_round(
            GeneratorConfig(),
            CellCoord(col=0, row=0),
            random.Random(0),
            diamond_probability=1.5,
        )


def safe_component_count(mines: frozenset[CellCoord]) -> int:
    remaining = set(all_coords()) - set(mines)
    components = 0
    while remaining:
        components += 1
        stack = [remaining.pop()]
        while stack:
            coord = stack.pop()
            for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                neighbor = CellCoord(col=coord.col + dcol, row=coord.row + drow)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
    return components


def mine_edge_count(mines: frozenset[CellCoord]) -> int:
    edges = 0
    for coord in mines:
        for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            neighbor = CellCoord(col=coord.col + dcol, row=coord.row + drow)
            if neighbor in mines and neighbor.index > coord.index:
                edges += 1
    return edges


@pytest.mark.parametrize("hypothesis", [GeneratorHypothesis.H7, GeneratorHypothesis.H8])
@pytest.mark.parametrize("first_click", FIRST_CLICKS)
def test_h7_h8_safe_cells_are_connected(
    hypothesis: GeneratorHypothesis,
    first_click: CellCoord,
) -> None:
    config = GeneratorConfig(hypothesis=hypothesis)
    for seed in range(30):
        generated = generate_round(config, first_click, random.Random(seed))
        assert safe_component_count(generated.mines) == 1


def test_h7_h8_reuse_the_h2_clear_set() -> None:
    first_click = CellCoord(col=2, row=0)
    for hypothesis in (GeneratorHypothesis.H7, GeneratorHypothesis.H8):
        for seed in range(20):
            h2 = generate_round(
                GeneratorConfig(hypothesis=GeneratorHypothesis.H2),
                first_click,
                random.Random(seed),
            )
            actual = generate_round(
                GeneratorConfig(hypothesis=hypothesis),
                first_click,
                random.Random(seed),
            )
            assert h2.clear_cells == actual.clear_cells
            for coord in actual.clear_cells - {first_click}:
                assert abs(coord.col - first_click.col) + abs(coord.row - first_click.row) == 1


def test_h8_default_lambda_is_the_mixed_refit_and_legacy_values_are_kept() -> None:
    assert DEFAULT_H8_EDGE_LAMBDA == 0.05
    assert H8_ALL8_EDGE_LAMBDA == 0.48
    assert H8_LEGACY_EDGE_LAMBDA == 0.45
    assert GeneratorConfig(hypothesis=GeneratorHypothesis.H8).soft_mine_edge_lambda == 0.05


def test_h8_lambda_zero_reproduces_h7() -> None:
    first_click = CellCoord(col=1, row=3)
    h7 = GeneratorConfig(hypothesis=GeneratorHypothesis.H7)
    h8 = GeneratorConfig(hypothesis=GeneratorHypothesis.H8, soft_mine_edge_lambda=0.0)
    for seed in range(25):
        expected = generate_round(h7, first_click, random.Random(seed), diamond_probability=0.2)
        actual = generate_round(h8, first_click, random.Random(seed), diamond_probability=0.2)

        assert actual == expected


def test_h8_positive_lambda_reduces_mine_edges() -> None:
    first_click = CellCoord(col=1, row=3)
    h7 = GeneratorConfig(hypothesis=GeneratorHypothesis.H8, soft_mine_edge_lambda=0.0)
    h8 = GeneratorConfig(hypothesis=GeneratorHypothesis.H8, soft_mine_edge_lambda=1.0)
    h7_edges = [
        mine_edge_count(generate_round(h7, first_click, random.Random(seed)).mines)
        for seed in range(400)
    ]
    h8_edges = [
        mine_edge_count(generate_round(h8, first_click, random.Random(seed)).mines)
        for seed in range(400)
    ]

    assert sum(h8_edges) / len(h8_edges) < sum(h7_edges) / len(h7_edges)


def test_h8_permits_three_adjacent_safe_cells_and_rare_four_runs() -> None:
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H8)
    first_click = CellCoord(col=0, row=0)
    saw_three_adjacent = False
    saw_four_run = False
    for seed in range(2000):
        generated = generate_round(config, first_click, random.Random(seed))
        saw_three_adjacent = saw_three_adjacent or has_three_adjacent_safe_cell(generated.mines)
        saw_four_run = saw_four_run or has_four_run(generated.mines)
        if saw_three_adjacent and saw_four_run:
            return
    pytest.fail("H8 did not produce both a three-adjacent safe cell and a four-run in 2000 boards")


def test_h8_is_deterministic_for_a_fixed_seed() -> None:
    first_click = CellCoord(col=1, row=3)
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H8)
    for seed in range(20):
        first = generate_round(config, first_click, random.Random(seed))
        second = generate_round(config, first_click, random.Random(seed))
        assert first == second


def test_invalid_soft_mine_edge_lambda_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GeneratorConfig(soft_mine_edge_lambda=-0.1)
    with pytest.raises(ValidationError):
        GeneratorConfig(soft_mine_edge_lambda=float("inf"))
    with pytest.raises(ValidationError):
        GeneratorConfig(soft_mine_edge_lambda=float("nan"))
