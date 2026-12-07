import json
import random

from niko_sweeper.analytics.generator_audit import (
    audit_dataset,
    board_structure,
    run_generator_audit,
)
from niko_sweeper.analytics.generator_fitting import ObservedBoard
from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, RewardType
from niko_sweeper.domain.game import Game
from niko_sweeper.simulator.generator import generate_round
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis


def game_from_mines(mines: frozenset[CellCoord]) -> Game:
    cells = [
        Cell(coord=coord, state=CellState.BOMB)
        if coord in mines
        else Cell(
            coord=coord,
            state=CellState.POST_LOSS,
            reward=RewardType.MONEY_BAG,
        )
        for coord in all_coords()
    ]
    return Game(
        bet="100",
        board=Board(cells=tuple(cells)),
        outcome=GameOutcome.LOSS,
        mine_count=len(mines),
    )


def test_board_structure_flags_four_run_three_adjacent_and_connectivity() -> None:
    mines = frozenset(
        {
            CellCoord(col=0, row=0),
            CellCoord(col=1, row=0),
            CellCoord(col=2, row=0),
            CellCoord(col=3, row=0),
            CellCoord(col=0, row=1),
            CellCoord(col=2, row=1),
            CellCoord(col=3, row=2),
            CellCoord(col=3, row=3),
        }
    )

    structure = board_structure(mines)

    assert structure.four_runs == 1
    assert structure.safe_three_adjacent >= 1
    assert structure.safe_four_adjacent == 0


def test_audit_dataset_reports_safe_connectivity() -> None:
    connected = ObservedBoard(mines=frozenset(list(all_coords())[:8]), mine_count=8)
    isolated = ObservedBoard(
        mines=frozenset(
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
        ),
        mine_count=8,
    )

    audit = audit_dataset("synthetic", "memory", [connected, isolated])

    assert audit.n_boards == 2
    assert audit.h7_connected_boards == 1
    assert audit.h7_rate == 0.5
    assert audit.features["safe_components"].mean == 1.5


def test_run_generator_audit_writes_results_and_report(tmp_path) -> None:
    rng = random.Random(4242)
    games = []
    for _ in range(16):
        first_click = rng.choice(list(all_coords()))
        generated = generate_round(
            GeneratorConfig(hypothesis=GeneratorHypothesis.H8, mine_prior=(1.0, 0.0)),
            first_click,
            rng,
        )
        games.append(game_from_mines(generated.mines))

    result = run_generator_audit(
        games,
        new_source="synthetic.jsonl",
        out_dir=tmp_path,
        command="niko generator-audit --jsonl synthetic.jsonl",
        seed=3,
        simulations=10,
        legacy_simulations=5,
    )

    results_path = tmp_path / "results.json"
    report_path = tmp_path / "report.md"
    assert results_path.is_file()
    assert report_path.is_file()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["selected_model"] in {"H7", "H8"}
    assert payload["new_dataset"]["n_boards"] == 16
    assert "selected_model" in payload
    assert result.selected_model in {"H7", "H8"}
    assert "Universal" in result.h7_verdict
