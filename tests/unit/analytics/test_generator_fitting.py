import random

import pytest
from pydantic import ValidationError

from niko_sweeper.analytics import generator_fitting
from niko_sweeper.analytics.generator_fitting import (
    HypothesisFit,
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

_LEGACY_HYPOTHESES = {
    GeneratorHypothesis.H1,
    GeneratorHypothesis.H2,
    GeneratorHypothesis.H3,
    GeneratorHypothesis.H4,
    GeneratorHypothesis.H5,
    GeneratorHypothesis.H6,
}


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


def test_observed_board_accepts_win_with_bombs_and_rejects_mine_free_boards() -> None:
    win_with_bombs = Game(bet="100", board=loss_board(8), outcome=GameOutcome.WIN)
    observed = ObservedBoard.from_game(win_with_bombs)
    assert observed.mine_count == 8

    win_without_bombs = Game(bet="100", board=loss_board(0), outcome=GameOutcome.WIN)
    with pytest.raises(ValueError, match="no bomb cells"):
        ObservedBoard.from_game(win_without_bombs)

    empty_loss = Game(bet="100", board=loss_board(0), outcome=GameOutcome.LOSS)
    with pytest.raises(ValueError, match="no bomb cells"):
        ObservedBoard.from_game(empty_loss)


def test_summary_reports_orthogonal_mine_pattern_rates() -> None:
    top_and_bottom_rows = {CellCoord(col=col, row=0) for col in range(4)} | {
        CellCoord(col=col, row=6) for col in range(4)
    }
    two_blocks = {CellCoord(col=col, row=row) for row in (2, 3, 5, 6) for col in (1, 2)}

    summary = summarize_boards(
        [
            board_from_mines(top_and_bottom_rows, None),
            board_from_mines(two_blocks, None),
        ]
    )

    assert summary.three_run_rate == pytest.approx(2.0)
    assert summary.three_block_rate == pytest.approx(1.0)
    assert summary.four_run_rate == pytest.approx(0.5)
    assert summary.three_plus_safe_rate == pytest.approx(0.0)
    assert summary.adjacency_rate == pytest.approx(7.0)


def test_summary_reports_three_plus_safe_cell_fraction() -> None:
    mines = {
        CellCoord(col=1, row=2),
        CellCoord(col=1, row=4),
        CellCoord(col=0, row=3),
        CellCoord(col=2, row=5),
        CellCoord(col=3, row=5),
        CellCoord(col=2, row=6),
        CellCoord(col=3, row=6),
        CellCoord(col=0, row=6),
    }

    summary = summarize_boards([board_from_mines(mines, None)])

    assert summary.three_plus_safe_rate == pytest.approx(1 / 20)


def test_summary_distance_includes_every_pattern_rate() -> None:
    block_board = board_from_mines(
        {CellCoord(col=col, row=row) for row in (2, 3, 5, 6) for col in (1, 2)},
        None,
    )
    base = summarize_boards([block_board])

    for field_name in (
        "three_run_rate",
        "three_block_rate",
        "four_run_rate",
        "three_plus_safe_rate",
        "adjacency_rate",
    ):
        bumped = base.model_copy(update={field_name: getattr(base, field_name) + 1.0})
        assert summary_distance(base, bumped) == pytest.approx(1.0)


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


def test_h5_simulated_boards_have_zero_three_plus_and_four_run() -> None:
    rng = random.Random(77)
    boards = []
    for _ in range(25):
        first_click = rng.choice(list(all_coords()))
        generated = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H5),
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

    summary = summarize_boards(boards)

    assert summary.three_plus_safe_rate == 0.0
    assert summary.four_run_rate == 0.0


def test_compare_includes_all_legacy_hypotheses_and_current_summaries() -> None:
    rng = random.Random(303)
    boards = []
    for _ in range(12):
        first_click = rng.choice(list(all_coords()))
        generated = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H5),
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

    report = compare_generator_hypotheses(boards, simulations_per_hypothesis=15, seed=5)

    assert len(report.candidates) == 6
    assert {candidate.hypothesis for candidate in report.candidates} == {
        GeneratorHypothesis.H1,
        GeneratorHypothesis.H2,
        GeneratorHypothesis.H3,
        GeneratorHypothesis.H4,
        GeneratorHypothesis.H5,
        GeneratorHypothesis.H6,
    }
    assert report.era == "legacy"
    assert report.observed_summary.three_plus_safe_rate == 0.0
    h5_fit = next(
        candidate
        for candidate in report.candidates
        if candidate.hypothesis is GeneratorHypothesis.H5
    )
    h6_fit = next(
        candidate
        for candidate in report.candidates
        if candidate.hypothesis is GeneratorHypothesis.H6
    )
    for fit in (h5_fit, h6_fit):
        assert fit.summary.three_plus_safe_rate == 0.0
        assert fit.summary.four_run_rate == 0.0


def test_h6_is_selected_only_when_its_summary_distance_is_lower() -> None:
    summary = summarize_boards([board_from_mines(set(list(all_coords())[:8]), None)])
    warnings: list[str] = []
    h6 = HypothesisFit(
        hypothesis=GeneratorHypothesis.H6,
        distance=0.30,
        posterior_predictive_p=0.5,
        summary=summary,
    )
    candidates = [
        HypothesisFit(
            hypothesis=hypothesis,
            distance=distance,
            posterior_predictive_p=0.5,
            summary=summary,
        )
        for hypothesis, distance in (
            (GeneratorHypothesis.H1, 0.90),
            (GeneratorHypothesis.H2, 0.90),
            (GeneratorHypothesis.H3, 0.90),
            (GeneratorHypothesis.H4, 0.90),
            (GeneratorHypothesis.H5, 0.40),
            (GeneratorHypothesis.H6, 0.30),
        )
    ]

    selected, reason = generator_fitting._select_hypothesis(h6, candidates, warnings)

    assert selected is GeneratorHypothesis.H6
    assert "lower than H5" in reason
    assert "H5 remains the hard baseline" in reason
    assert any("soft statistical refinement" in warning for warning in warnings)


def test_h5_remains_selected_when_h6_is_worse_or_tied() -> None:
    summary = summarize_boards([board_from_mines(set(list(all_coords())[:8]), None)])
    for h6_distance in (0.40, 0.50):
        warnings: list[str] = []
        h5 = HypothesisFit(
            hypothesis=GeneratorHypothesis.H5,
            distance=0.40,
            posterior_predictive_p=0.5,
            summary=summary,
        )
        h6 = HypothesisFit(
            hypothesis=GeneratorHypothesis.H6,
            distance=h6_distance,
            posterior_predictive_p=0.5,
            summary=summary,
        )

        selected, reason = generator_fitting._select_hypothesis(h5, [h5, h6], warnings)

        assert selected is GeneratorHypothesis.H5
        assert "H6 does not improve on H5" in reason
        assert any("H6 is a soft refinement" in warning for warning in warnings)


def test_proxy_candidates_are_never_selected_over_h5() -> None:
    summary = summarize_boards([board_from_mines(set(list(all_coords())[:8]), None)])
    warnings: list[str] = []
    proxy = HypothesisFit(
        hypothesis=GeneratorHypothesis.H1,
        distance=0.05,
        posterior_predictive_p=0.5,
        summary=summary,
    )
    h5 = HypothesisFit(
        hypothesis=GeneratorHypothesis.H5,
        distance=0.40,
        posterior_predictive_p=0.5,
        summary=summary,
    )
    h6 = HypothesisFit(
        hypothesis=GeneratorHypothesis.H6,
        distance=0.50,
        posterior_predictive_p=0.5,
        summary=summary,
    )

    selected, reason = generator_fitting._select_hypothesis(proxy, [proxy, h5, h6], warnings)

    assert selected is GeneratorHypothesis.H5
    assert "H1" in reason
    assert "proxy candidates" in reason


@pytest.mark.slow
def test_h5_observed_boards_rank_h5_first() -> None:
    rng = random.Random(5150)
    boards = []
    for _ in range(120):
        first_click = rng.choice(list(all_coords()))
        generated = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H5),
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
        simulations_per_hypothesis=1000,
        seed=31,
    )

    assert report.best_hypothesis is GeneratorHypothesis.H5
    assert {c.hypothesis for c in report.candidates} == _LEGACY_HYPOTHESES


@pytest.mark.slow
def test_h2_observed_boards_rank_h2_first() -> None:
    rng = random.Random(2024)
    boards = []
    for _ in range(300):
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
        simulations_per_hypothesis=400,
        seed=17,
    )

    assert report.best_hypothesis is GeneratorHypothesis.H2
    assert {c.hypothesis for c in report.candidates} == _LEGACY_HYPOTHESES


@pytest.mark.slow
def test_h4_observed_boards_rank_h4_first() -> None:
    rng = random.Random(4242)
    boards = []
    for _ in range(120):
        first_click = rng.choice(list(all_coords()))
        generated = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H4),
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
        seed=23,
    )

    assert report.best_hypothesis is GeneratorHypothesis.H4
    assert {c.hypothesis for c in report.candidates} == _LEGACY_HYPOTHESES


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


def test_summary_reports_safe_connectivity_and_isolation() -> None:
    connected_mines = frozenset(list(all_coords())[:8])
    isolated_safe_mines = frozenset(
        {
            CellCoord(col=0, row=3),
            CellCoord(col=2, row=3),
            CellCoord(col=1, row=2),
            CellCoord(col=1, row=4),
            CellCoord(col=3, row=0),
            CellCoord(col=3, row=1),
            CellCoord(col=0, row=0),
            CellCoord(col=2, row=0),
        }
    )

    connected = summarize_boards([board_from_mines(set(connected_mines), None)])
    disconnected = summarize_boards([board_from_mines(set(isolated_safe_mines), None)])

    assert connected.safe_disconnected_rate == 0.0
    assert connected.isolated_safe_rate == 0.0
    assert disconnected.safe_disconnected_rate == 1.0
    assert disconnected.isolated_safe_rate == 1.0


def test_summary_accepts_observed_three_adjacent_and_four_run_boards() -> None:
    # Top-row four-run plus a safe cell at (1,1) with three mine neighbours.
    mines = {
        CellCoord(col=0, row=0),
        CellCoord(col=1, row=0),
        CellCoord(col=2, row=0),
        CellCoord(col=3, row=0),
        CellCoord(col=0, row=1),
        CellCoord(col=2, row=1),
        CellCoord(col=3, row=2),
        CellCoord(col=3, row=3),
    }

    observed = ObservedBoard(mines=frozenset(mines), mine_count=8)
    summary = summarize_boards([observed])

    assert summary.four_run_rate == 1.0
    assert summary.three_plus_safe_rate > 0.0


def test_new_era_compare_includes_h7_and_h8() -> None:
    rng = random.Random(909)
    boards = []
    for _ in range(20):
        first_click = rng.choice(list(all_coords()))
        generated = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H8),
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
        simulations_per_hypothesis=25,
        seed=7,
        era="new",
        mine_prior=(1.0, 0.0),
    )

    assert len(report.candidates) == 8
    assert GeneratorHypothesis.H7 in {candidate.hypothesis for candidate in report.candidates}
    assert GeneratorHypothesis.H8 in {candidate.hypothesis for candidate in report.candidates}
    assert report.selected_hypothesis in (GeneratorHypothesis.H7, GeneratorHypothesis.H8)
    assert report.era == "new"


def test_new_era_selects_h8_only_when_it_improves_h7() -> None:
    summary = summarize_boards([board_from_mines(set(list(all_coords())[:8]), None)])
    warnings: list[str] = []
    h7 = HypothesisFit(
        hypothesis=GeneratorHypothesis.H7,
        distance=0.50,
        posterior_predictive_p=0.5,
        summary=summary,
    )
    h8 = HypothesisFit(
        hypothesis=GeneratorHypothesis.H8,
        distance=0.30,
        posterior_predictive_p=0.5,
        summary=summary,
    )

    selected, reason = generator_fitting._select_hypothesis(h8, [h7, h8], warnings, "new")

    assert selected is GeneratorHypothesis.H8
    assert "lower than H7" in reason
    assert any("statistical model" in warning for warning in warnings)


def test_new_era_keeps_h7_when_h8_does_not_improve() -> None:
    summary = summarize_boards([board_from_mines(set(list(all_coords())[:8]), None)])
    warnings: list[str] = []
    h7 = HypothesisFit(
        hypothesis=GeneratorHypothesis.H7,
        distance=0.30,
        posterior_predictive_p=0.5,
        summary=summary,
    )
    h8 = HypothesisFit(
        hypothesis=GeneratorHypothesis.H8,
        distance=0.35,
        posterior_predictive_p=0.5,
        summary=summary,
    )

    selected, reason = generator_fitting._select_hypothesis(h8, [h7, h8], warnings, "new")

    assert selected is GeneratorHypothesis.H7
    assert "does not improve on H7" in reason
    assert any("connectivity baseline" in warning for warning in warnings)
