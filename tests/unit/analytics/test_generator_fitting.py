import random

import pytest
from pydantic import ValidationError

from niko_sweeper.analytics.generator_fitting import (
    ObservedBoard,
    compare_generator_hypotheses,
    laplace_mine_prior,
    summarize_boards,
    summary_distance,
)
from niko_sweeper.domain.board import CELL_COUNT, Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, RewardType
from niko_sweeper.domain.game import Game
from niko_sweeper.simulator import GeneratorConfig, GeneratorHypothesis, generate_round


def loss_board(bombs: int) -> Board:
    coords = list(all_coords())
    cells = [
        Cell(coord=coord, state=CellState.BOMB)
        if index < bombs
        else Cell(
            coord=coord,
            state=CellState.POST_LOSS,
            adjacent_mines=0,
            reward=RewardType.MONEY_BAG,
        )
        for index, coord in enumerate(coords)
    ]
    return Board(cells=cells)


def make_loss_game(bombs: int = 8) -> Game:
    return Game(bet="100", board=loss_board(bombs), outcome=GameOutcome.LOSS)


def board_from_mines(mines: set[CellCoord], first_click: CellCoord | None) -> ObservedBoard:
    return ObservedBoard(mines=frozenset(mines), mine_count=len(mines), first_click=first_click)


def test_observed_board_from_loss_game() -> None:
    game = make_loss_game(8)
    observed = ObservedBoard.from_game(game)

    assert observed.mine_count == 8
    assert len(observed.mines) == 8
    assert observed.first_click is None


def test_observed_board_rejects_non_loss_and_mine_free_boards() -> None:
    win = Game(bet="100", board=loss_board(0), outcome=GameOutcome.WIN)
    with pytest.raises(ValueError, match="only loss boards"):
        ObservedBoard.from_game(win)

    empty_loss = Game(bet="100", board=loss_board(0), outcome=GameOutcome.LOSS)
    with pytest.raises(ValueError, match="no bomb cells"):
        ObservedBoard.from_game(empty_loss)


def test_laplace_prior_smooths_small_samples() -> None:
    coords = list(all_coords())
    boards = [
        board_from_mines(set(coords[:8]), None),
        board_from_mines(set(coords[:8]), None),
        board_from_mines(set(coords[:9]), None),
    ]

    assert laplace_mine_prior(boards) == (3 / 5, 2 / 5)


def test_summary_reports_first_click_neighbourhood_rates() -> None:
    first_click = CellCoord(col=1, row=3)
    neighbor_mines = {CellCoord(col=1, row=2), CellCoord(col=1, row=4)}
    neighbours = {
        CellCoord(col=1, row=2),
        CellCoord(col=1, row=4),
        CellCoord(col=0, row=3),
        CellCoord(col=2, row=3),
    }
    forbidden = neighbours | {first_click}
    rest_pool = [coord for coord in all_coords() if coord not in forbidden]
    mines = neighbor_mines | set(rest_pool[:6])
    board = board_from_mines(mines, first_click)

    summary = summarize_boards([board])

    assert summary.first_click_neighbor_rate == pytest.approx(2 / 4)
    assert summary.first_click_rest_rate == pytest.approx(6 / (CELL_COUNT - 4))
    assert summary.n_boards == 1
    assert summary.mine_count_prior[0] >= 0.5


def test_summary_distance_is_zero_for_identical_summaries() -> None:
    board = board_from_mines(set(list(all_coords())[:8]), None)
    summary = summarize_boards([board])

    assert summary_distance(summary, summary) == 0.0


def test_compare_is_deterministic_for_a_fixed_seed() -> None:
    rng = random.Random(11)
    boards = []
    for _ in range(20):
        first_click = rng.choice(list(all_coords()))
        generated = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H2),
            first_click,
            rng,
        )
        boards.append(
            ObservedBoard(
                mines=generated.mines,
                mine_count=generated.mine_count,
                first_click=first_click,
            )
        )

    first = compare_generator_hypotheses(boards, simulations_per_hypothesis=20, seed=9)
    second = compare_generator_hypotheses(boards, simulations_per_hypothesis=20, seed=9)

    assert first.best_hypothesis == second.best_hypothesis
    assert [c.distance for c in first.candidates] == [c.distance for c in second.candidates]
    assert [c.posterior_predictive_p for c in first.candidates] == [
        c.posterior_predictive_p for c in second.candidates
    ]


def test_unknown_first_click_warns_and_omits_that_statistic() -> None:
    boards = [
        board_from_mines(set(list(all_coords())[:8]), None),
        board_from_mines(set(list(all_coords())[1:9]), None),
    ]

    report = compare_generator_hypotheses(boards, simulations_per_hypothesis=10, seed=3)

    assert report.first_click_known is False
    assert report.observed_summary.first_click_neighbor_rate is None
    assert any("first click is unknown" in warning for warning in report.warnings)


@pytest.mark.slow
def test_h2_observed_boards_rank_h2_first() -> None:
    rng = random.Random(2024)
    boards = []
    for _ in range(120):
        first_click = rng.choice(list(all_coords()))
        generated = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H2),
            first_click,
            rng,
        )
        boards.append(
            ObservedBoard(
                mines=generated.mines,
                mine_count=generated.mine_count,
                first_click=first_click,
            )
        )

    report = compare_generator_hypotheses(
        boards,
        simulations_per_hypothesis=200,
        seed=17,
    )

    assert report.best_hypothesis is GeneratorHypothesis.H2
    assert {c.hypothesis for c in report.candidates} == set(GeneratorHypothesis)


def test_observed_board_requires_mine_count_eight_or_nine() -> None:
    mines = frozenset(list(all_coords())[:8])

    with pytest.raises(ValidationError, match="greater than or equal to 8"):
        ObservedBoard(mines=mines, mine_count=7)
    with pytest.raises(ValidationError, match="less than or equal to 9"):
        ObservedBoard(mines=mines, mine_count=10)


def test_observed_board_rejects_first_click_inside_mines() -> None:
    mines = frozenset(list(all_coords())[:8])
    first_click = next(iter(mines))

    with pytest.raises(ValidationError, match="must be safe"):
        ObservedBoard(mines=mines, mine_count=8, first_click=first_click)
