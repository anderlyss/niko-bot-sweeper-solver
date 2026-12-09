import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from typer.main import get_command
from typer.testing import CliRunner

from niko_sweeper import __version__
from niko_sweeper.cli import app
from niko_sweeper.domain.board import CELL_COUNT, Board, Cell, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind, RewardType
from niko_sweeper.domain.game import Game

START = datetime(2024, 1, 1, tzinfo=UTC)


def build_board(*, bombs: int = 0, revealed: int = 0) -> Board:
    coords = list(all_coords())
    cells: list[Cell] = []
    index = 0
    for _ in range(bombs):
        cells.append(Cell(coord=coords[index], state=CellState.BOMB))
        index += 1
    for _ in range(revealed):
        cells.append(
            Cell(
                coord=coords[index],
                state=CellState.REVEALED,
                adjacent_mines=0,
                reward=RewardType.DIAMOND if index % 2 else RewardType.MONEY_BAG,
            )
        )
        index += 1
    while index < CELL_COUNT:
        cells.append(Cell(coord=coords[index], state=CellState.HIDDEN))
        index += 1
    return Board(cells=tuple(cells))


def make_win_game(index: int) -> Game:
    opened = 6 + index
    bet = Decimal(100 + 25 * index)
    payout = Decimal(str(50 + 10 * index))
    return Game(
        bet=bet,
        payout=payout,
        payout_kind=PayoutKind.GROSS,
        outcome=GameOutcome.WIN,
        board=build_board(revealed=opened),
        created_at=START + timedelta(minutes=index),
    )


def make_loss_game(index: int) -> Game:
    return Game(
        bet=Decimal("100"),
        payout=Decimal("0"),
        payout_kind=PayoutKind.GROSS,
        outcome=GameOutcome.LOSS,
        board=build_board(bombs=8),
        created_at=START + timedelta(minutes=index),
    )


def write_games(path: Path) -> None:
    games = [make_win_game(index) for index in range(8)]
    games += [make_loss_game(20), make_loss_game(21)]
    path.write_text(
        "\n".join(game.model_dump_json() for game in games) + "\n",
        encoding="utf-8",
    )


def build_final_win_board(*, mines: int, revealed: int) -> Board:
    coords = list(all_coords())
    cells: list[Cell] = []
    index = 0
    for _ in range(mines):
        cells.append(Cell(coord=coords[index], state=CellState.BOMB))
        index += 1
    for _ in range(revealed):
        cells.append(
            Cell(
                coord=coords[index],
                state=CellState.REVEALED,
                adjacent_mines=0,
                reward=RewardType.DIAMOND if index % 4 == 0 else RewardType.MONEY_BAG,
            )
        )
        index += 1
    while index < CELL_COUNT:
        cells.append(
            Cell(
                coord=coords[index],
                state=CellState.POST_LOSS,
                adjacent_mines=0,
                reward=RewardType.MONEY_BAG,
            )
        )
        index += 1
    return Board(cells=tuple(cells))


def make_fitted_win_game(index: int, *, mines: int, revealed: int) -> Game:
    board = build_final_win_board(mines=mines, revealed=revealed)
    diamonds = sum(
        cell.reward is RewardType.DIAMOND
        for cell in board.cells
        if cell.state is CellState.REVEALED
    )
    bags = revealed - diamonds
    perfect = revealed == CELL_COUNT - mines
    bet = Decimal(1000 + 250 * index)
    bag_equivalent = Decimal(bags) + Decimal("1.18") * Decimal(diamonds)
    ratio = Decimal("0.1") + Decimal("0.04") * bag_equivalent
    if perfect:
        ratio += Decimal("0.5")
    if mines == 9:
        ratio += Decimal("0.1")
    return Game(
        bet=bet,
        payout=bet * ratio,
        payout_kind=PayoutKind.GROSS,
        outcome=GameOutcome.WIN,
        board=board,
        created_at=START + timedelta(minutes=index),
    )


def write_strategy_games(path: Path) -> None:
    """Write a tiny dataset whose reward design has full rank for the fit."""
    games = [
        make_fitted_win_game(0, mines=9, revealed=5),
        make_fitted_win_game(1, mines=8, revealed=6),
        make_fitted_win_game(2, mines=9, revealed=7),
        make_fitted_win_game(3, mines=8, revealed=8),
        make_fitted_win_game(4, mines=9, revealed=9),
        make_fitted_win_game(5, mines=8, revealed=10),
        make_fitted_win_game(6, mines=9, revealed=CELL_COUNT - 9),
        make_fitted_win_game(7, mines=8, revealed=CELL_COUNT - 8),
        make_loss_game(20),
        make_loss_game(21),
    ]
    path.write_text(
        "\n".join(game.model_dump_json() for game in games) + "\n",
        encoding="utf-8",
    )


def test_version_command_is_preserved() -> None:
    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.output.strip() == __version__


def test_h8_pilot_default_bet_is_the_current_30k() -> None:
    command = get_command(app)
    h8_pilot = command.commands["h8-pilot"]
    bet = next(parameter for parameter in h8_pilot.params if parameter.name == "bet")

    assert str(bet.default) == "30000"


def test_analyze_jsonl_dataset(tmp_path: Path) -> None:
    path = tmp_path / "games.jsonl"
    write_games(path)

    result = CliRunner().invoke(app, ["analyze", "--jsonl", str(path)])

    assert result.exit_code == 0
    assert "Dataset" in result.output
    assert "Payout fit" in result.output
    assert "Observed profitability" in result.output


def test_report_command_writes_files(tmp_path: Path) -> None:
    path = tmp_path / "games.jsonl"
    out_dir = tmp_path / "report"
    write_games(path)

    result = CliRunner().invoke(
        app,
        [
            "report",
            "--jsonl",
            str(path),
            "--out",
            str(out_dir),
            "--simulations",
            "5",
            "--games-per-hour",
            "10",
            "--seed",
            "2",
        ],
    )

    assert result.exit_code == 0
    assert "Report written" in result.output
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "manifest.json").is_file()


def test_strategy_command_compares_belief_and_oracle(tmp_path: Path) -> None:
    path = tmp_path / "games.jsonl"
    write_strategy_games(path)

    result = CliRunner().invoke(
        app,
        [
            "strategy",
            "--jsonl",
            str(path),
            "--simulations",
            "2",
            "--oracle-games",
            "3",
            "--h6-samples",
            "2",
            "--no-mcmc",
            "--seed",
            "1",
        ],
    )

    assert result.exit_code == 0
    assert "Strategy comparison" in result.output
    assert "observed" in result.output
    assert "Headroom" in result.output
    assert "oracle" in result.output
    assert "5.8A rejection sampler" in result.output


def test_strategy_command_runs_mcmc_belief(tmp_path: Path) -> None:
    path = tmp_path / "games.jsonl"
    write_strategy_games(path)

    result = CliRunner().invoke(
        app,
        [
            "strategy",
            "--jsonl",
            str(path),
            "--simulations",
            "1",
            "--oracle-games",
            "1",
            "--mcmc-samples",
            "2",
            "--mcmc-burn-in",
            "2",
            "--cash-out-value",
            "1.0",
            "--seed",
            "1",
        ],
    )

    assert result.exit_code == 0
    assert "H6 MCMC" in result.output
    assert "H6-aware" in result.output
    assert "threshold" in result.output
    assert "Headroom" in result.output


def test_solve_board_json(tmp_path: Path) -> None:
    board = Board(cells=tuple(Cell(coord=coord, state=CellState.HIDDEN) for coord in all_coords()))
    path = tmp_path / "board.json"
    path.write_text(board.to_json(), encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["solve", "--board-json", str(path), "--mine-count", "8"],
    )

    assert result.exit_code == 0
    assert "Hidden-cell probabilities" in result.output
    assert "Best click" in result.output


def test_missing_source_exits_nonzero() -> None:
    result = CliRunner().invoke(app, ["analyze"])

    assert result.exit_code != 0


def test_cli_import_does_not_load_heavy_analytics_modules() -> None:
    program = (
        "import sys\n"
        "import niko_sweeper.cli\n"
        "assert 'matplotlib' not in sys.modules\n"
        "assert 'statsmodels' not in sys.modules\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_strategy_command_runs_pimc_lookahead(tmp_path: Path) -> None:
    path = tmp_path / "games.jsonl"
    write_strategy_games(path)

    result = CliRunner().invoke(
        app,
        [
            "strategy",
            "--jsonl",
            str(path),
            "--simulations",
            "1",
            "--oracle-games",
            "1",
            "--mcmc-samples",
            "2",
            "--mcmc-burn-in",
            "2",
            "--pimc",
            "--pimc-worlds",
            "2",
            "--pimc-actions",
            "2",
            "--pimc-max-steps",
            "2",
            "--seed",
            "1",
        ],
    )

    assert result.exit_code == 0
    assert "PIMC" in result.output
    assert "PIMC headroom" in result.output
    assert "Verdict (PIMC)" in result.output
    assert "not the exact optimal POMDP" in result.output


def write_all8_games(path: Path) -> None:
    revealed = (5, 8, 11, 14, 17, 20, 20, 7)
    games = [
        make_fitted_win_game(index, mines=8, revealed=count) for index, count in enumerate(revealed)
    ]
    games += [make_loss_game(20), make_loss_game(21)]
    path.write_text(
        "\n".join(game.model_dump_json() for game in games) + "\n",
        encoding="utf-8",
    )


def test_report_command_runs_all8_payout_mode(tmp_path: Path) -> None:
    path = tmp_path / "all8.jsonl"
    out_dir = tmp_path / "all8-report"
    write_all8_games(path)

    result = CliRunner().invoke(
        app,
        [
            "report",
            "--jsonl",
            str(path),
            "--out",
            str(out_dir),
            "--payout-mode",
            "all8",
            "--simulations",
            "2",
            "--seed",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    markdown = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Feature mode: `all8`" in markdown
    assert "Diamond multiplier comparison" in markdown
