import json
from pathlib import Path

import numpy as np
import pytest

from niko_sweeper.domain.board import CellCoord
from niko_sweeper.domain.enums import CellState, GameOutcome, RewardType
from niko_sweeper.domain.game import Game
from niko_sweeper.ingest.board import BoardObservation, CellObservation, DetectedState
from niko_sweeper.ingest.ocr import HeaderInfo, IngestEndReason, WalletInfo
from niko_sweeper.ingest.pipeline import (
    BetMapMismatchError,
    GameBuildError,
    IngestCollector,
    VideoMetadata,
    build_game,
    probe_video_metadata,
    write_games_jsonl,
)

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "vision"
PERFECT_GRID = ("GGGG", "RGRG", "RGGR", "GRGR", "GGGG", "GRGG", "RGGR")
PERFECT_GRID_2 = ("RGGG", "RGRG", "RGGR", "GRGR", "GGGG", "GGGG", "RGGR")
BOOM_GRID = ("XXXX", "XXXR", "RRXX", "RXXR", "GXXX", "GRRX", "GRRX")
BOOM_GRID_2 = ("XXXX", "XXXR", "RRXX", "RXXR", "GXXX", "GRRX", "GRGX")
CASH_GRID = ("GGGG", "RGRG", "RGGR", "GRGR", "GGGG", "GRGX", "RGGR")


def expected_boards() -> dict[str, dict[str, object]]:
    payload = json.loads((FIXTURE_DIR / "expected_boards.json").read_text(encoding="utf-8"))
    return payload


def make_observation(
    grid: tuple[str, ...],
    *,
    top: int = 40,
    confidence: float = 0.8,
    missing_reward_at: tuple[int, int] | None = None,
) -> BoardObservation:
    cells: list[CellObservation] = []
    red_count = 0
    for row, line in enumerate(grid):
        for col, symbol in enumerate(line):
            coord = CellCoord(col=col, row=row)
            if symbol == "R":
                red_count += 1
                cells.append(
                    CellObservation(
                        coord=coord,
                        state=DetectedState.BOMB,
                        reward=None,
                        fill_confidence=0.95,
                        reward_confidence=1.0,
                    )
                )
                continue
            state = DetectedState.POST_LOSS if symbol == "X" else DetectedState.OPENED
            reward: RewardType | None = (
                RewardType.DIAMOND if (row + col) % 2 else RewardType.MONEY_BAG
            )
            if missing_reward_at == (col, row):
                reward = None
            cells.append(
                CellObservation(
                    coord=coord,
                    state=state,
                    reward=reward,
                    fill_confidence=0.9,
                    reward_confidence=0.0 if reward is None else 0.8,
                )
            )
    return BoardObservation(
        top=top,
        cells=tuple(cells),
        red_count=red_count,
        confidence=confidence,
    )


def header(reason: IngestEndReason, raw: str = "header", confidence: float = 0.9) -> HeaderInfo:
    return HeaderInfo(reason=reason, raw_text=raw, confidence=confidence)


def wallet(balance: int, net: int, confidence: float = 0.9) -> WalletInfo:
    return WalletInfo(
        balance=balance,
        net=net,
        bet=balance - net,
        raw_text=f"Wallet: {balance} ({net})",
        confidence=confidence,
    )


def fixture_board(filename: str) -> tuple[np.ndarray, BoardObservation]:
    from PIL import Image  # noqa: PLC0415

    from niko_sweeper.ingest.board import detect_boards  # noqa: PLC0415

    image = np.asarray(Image.open(FIXTURE_DIR / filename).convert("RGB"))
    boards = detect_boards(image)
    assert len(boards) == 1
    return image, boards[0]


@pytest.mark.vision
@pytest.mark.parametrize("filename", ["board_boom.png", "board_perfect.png"])
def test_build_game_from_committed_fixture(filename: str) -> None:
    image, board = fixture_board(filename)
    expected = expected_boards()[filename]
    wallet_balance, wallet_net = expected["wallet"]
    reason = IngestEndReason[expected["header"]]

    game = build_game(
        board,
        image,
        header(reason, expected["header_text"]),
        WalletInfo(
            balance=wallet_balance,
            net=wallet_net,
            bet=wallet_balance - wallet_net,
            raw_text=f"Wallet: {wallet_balance} ({wallet_net})",
            confidence=0.85,
        ),
        "player",
        "a" * 64,
        "samples/round.mkv",
        12.5,
        7,
    )

    assert game.bet == 25000
    assert game.mine_count == expected["red_count"]
    assert game.provenance.crop_profile_id == 7
    assert game.provenance.ocr_confidence is not None
    assert game.provenance.ocr_confidence > 0.5
    assert all(
        cell.reward is not None for cell in game.board.cells if cell.state is not CellState.BOMB
    )
    assert no_hidden_cells(game)

    if filename == "board_boom.png":
        assert game.outcome is GameOutcome.LOSS
        assert game.payout == 0
        assert game.net == -25000
        assert any(cell.state is CellState.POST_LOSS for cell in game.board.cells)
    else:
        assert game.outcome is GameOutcome.WIN
        assert game.payout == 53718
        assert game.net == 28718
        assert all(cell.state is not CellState.POST_LOSS for cell in game.board.cells)

    assert board_state_matches(game, tuple(expected["grid"]))
    rewards = expected["rewards"]
    assert isinstance(rewards, dict)
    for key, reward_name in rewards.items():
        col_text, row_text = key.split(",")
        cell = game.board.cells[int(row_text) * 4 + int(col_text)]
        assert cell.reward is not None
        assert cell.reward.value == reward_name


def no_hidden_cells(game: Game) -> bool:
    return all(cell.state is not CellState.HIDDEN for cell in game.board.cells)


def board_state_matches(game: Game, grid: tuple[str, ...]) -> bool:
    expected = {"R": CellState.BOMB, "X": CellState.POST_LOSS, "G": CellState.REVEALED}
    return all(
        cell.state is expected[grid[cell.coord.row][cell.coord.col]] for cell in game.board.cells
    )


def test_build_game_rejects_missing_evidence() -> None:
    board = make_observation(PERFECT_GRID)
    image = np.zeros((367, 315, 3), dtype=np.uint8)

    with pytest.raises(GameBuildError, match="missing wallet"):
        build_game(
            board, image, header(IngestEndReason.PERFECT_CLEAR), None, None, "a" * 64, "x", 1.0
        )

    with pytest.raises(GameBuildError, match="unknown end reason"):
        build_game(
            board,
            image,
            header(IngestEndReason.UNKNOWN),
            WalletInfo(0, 0, 0, "Wallet 0 (0)", 0.5),
            None,
            "a" * 64,
            "x",
            1.0,
        )

    with pytest.raises(GameBuildError, match="invalid bet"):
        build_game(
            make_observation(BOOM_GRID),
            image,
            header(IngestEndReason.BOMB),
            WalletInfo(0, -50, 50, "Wallet 0 (-50)", 0.5),
            None,
            "a" * 64,
            "x",
            1.0,
        )

    with pytest.raises(GameBuildError, match="missing reward"):
        build_game(
            make_observation(PERFECT_GRID, missing_reward_at=(0, 0)),
            image,
            header(IngestEndReason.PERFECT_CLEAR),
            wallet(53718, 28718),
            None,
            "a" * 64,
            "x",
            1.0,
        )


def test_collector_deduplicates_by_normalized_grid_wallet_and_end() -> None:
    collector = IngestCollector(video_sha256="a" * 64, source_path="samples/round.mkv")
    board = make_observation(PERFECT_GRID, confidence=0.8)
    parsed_wallet = wallet(53718, 28718)

    first = collector.add(
        board,
        header=header(IngestEndReason.PERFECT_CLEAR, confidence=0.5),
        wallet=parsed_wallet,
        player="alice",
        frame_time_sec=1.0,
    )
    duplicate = collector.add(
        board,
        header=header(IngestEndReason.PERFECT_CLEAR, confidence=0.95),
        wallet=parsed_wallet,
        player="alice",
        frame_time_sec=2.0,
    )

    assert first is not None
    assert duplicate is None
    assert collector.duplicates == 1

    result = collector.result(frames_seen=2, boards_found=2)
    assert len(result.games) == 1
    assert result.games[0].confidence == 0.8
    assert result.games[0].provenance.frame_time_sec == 2.0
    assert result.stats().duplicates == 1


def test_collector_records_rejection_reasons() -> None:
    collector = IngestCollector(video_sha256="a" * 64, source_path="samples/round.mkv")
    perfect = make_observation(PERFECT_GRID)

    collector.add(
        perfect,
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=None,
        player=None,
        frame_time_sec=1.0,
    )
    collector.add(
        perfect,
        header=header(IngestEndReason.UNKNOWN),
        wallet=WalletInfo(0, 0, 0, "Wallet 0 (0)", 0.5),
        player=None,
        frame_time_sec=2.0,
    )
    collector.add(
        make_observation(PERFECT_GRID, missing_reward_at=(1, 0)),
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=wallet(53718, 28718),
        player=None,
        frame_time_sec=3.0,
    )
    collector.add(
        make_observation(BOOM_GRID),
        header=header(IngestEndReason.BOMB),
        wallet=WalletInfo(0, -50, 50, "Wallet 0 (-50)", 0.5),
        player=None,
        frame_time_sec=4.0,
    )

    result = collector.result(frames_seen=4, boards_found=4)

    assert result.games == []
    assert result.rejection_counts == {
        "missing wallet": 1,
        "unknown end reason": 1,
        "missing reward at (1, 0)": 1,
        "invalid bet: 50": 1,
    }


def test_write_games_jsonl_round_trips(tmp_path: Path) -> None:
    game = build_game(
        make_observation(PERFECT_GRID),
        np.zeros((1, 1, 3), dtype=np.uint8),
        header(IngestEndReason.PERFECT_CLEAR),
        wallet(53718, 28718),
        "alice",
        "a" * 64,
        "samples/round.mkv",
        1.0,
    )
    path = tmp_path / "nested" / "games.jsonl"

    write_games_jsonl([game], path)

    payload = path.read_text(encoding="utf-8")
    assert payload.endswith("\n")
    loaded = [Game.model_validate_json(line) for line in payload.splitlines()]
    assert loaded == [game]


def test_probe_missing_video_returns_none(tmp_path: Path) -> None:
    assert probe_video_metadata(tmp_path / "missing.mkv") is None


def test_video_metadata_defaults_to_unknown_values() -> None:
    metadata = VideoMetadata()

    assert metadata.duration_sec is None
    assert metadata.sha256 is None


def test_build_game_uses_supplied_bet_for_a_production_win() -> None:
    game = build_game(
        make_observation(PERFECT_GRID),
        np.zeros((1, 1, 3), dtype=np.uint8),
        header(IngestEndReason.PERFECT_CLEAR),
        WalletInfo(162398, 10571, 151827, "Wallet: 162,398 (+10,571)", 0.9),
        None,
        "a" * 64,
        "samples/round.mkv",
        1.0,
        bet_override=30000,
        bet_source="user_bet_map",
    )

    assert game.bet == 30000
    assert game.payout == 40571
    assert game.net == 10571
    assert game.notes is not None and "user-supplied" in game.notes


def test_build_game_uses_minus_net_for_a_production_bomb() -> None:
    game = build_game(
        make_observation(BOOM_GRID),
        np.zeros((1, 1, 3), dtype=np.uint8),
        header(IngestEndReason.BOMB),
        WalletInfo(273525, -5000, 278525, "Wallet: 273,525 (-5,000)", 0.9),
        None,
        "a" * 64,
        "samples/round.mkv",
        1.0,
        bet_source="bomb_net",
        production_wallet=True,
    )

    assert game.bet == 5000
    assert game.payout == 0
    assert game.outcome is GameOutcome.LOSS
    assert game.notes is not None and "BOOM" in game.notes


def test_collector_assigns_non_bomb_bets_in_appearance_order() -> None:
    collector = IngestCollector(
        video_sha256="a" * 64,
        source_path="samples/round.mkv",
        bet_map=(300, 100),
    )
    first = make_observation(PERFECT_GRID)
    second = make_observation(PERFECT_GRID_2)

    collector.add(
        second,
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=WalletInfo(170000, 20000, 150000, "Wallet: 170,000 (+20,000)", 0.9),
        player=None,
        frame_time_sec=2.0,
    )
    collector.add(
        first,
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=WalletInfo(162398, 10571, 151827, "Wallet: 162,398 (+10,571)", 0.9),
        player=None,
        frame_time_sec=1.0,
    )

    result = collector.result(frames_seen=2, boards_found=2)

    assert [game.provenance.frame_time_sec for game in result.games] == [1.0, 2.0]
    assert [game.bet for game in result.games] == [300, 100]
    assert all(game.notes is not None and "user-supplied" in game.notes for game in result.games)


def test_collector_does_not_consume_a_bet_for_a_bomb() -> None:
    collector = IngestCollector(
        video_sha256="a" * 64,
        source_path="samples/round.mkv",
        bet_map=(300,),
    )
    collector.add(
        make_observation(BOOM_GRID),
        header=header(IngestEndReason.BOMB),
        wallet=WalletInfo(273525, -5000, 278525, "Wallet: 273,525 (-5,000)", 0.9),
        player=None,
        frame_time_sec=1.0,
    )
    collector.add(
        make_observation(PERFECT_GRID),
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=WalletInfo(162398, 10571, 151827, "Wallet: 162,398 (+10,571)", 0.9),
        player=None,
        frame_time_sec=2.0,
    )

    result = collector.result(frames_seen=2, boards_found=2)

    by_outcome = {game.outcome: game for game in result.games}
    assert by_outcome[GameOutcome.LOSS].bet == 5000
    assert by_outcome[GameOutcome.WIN].bet == 300


def test_collector_rejects_a_bet_map_count_mismatch() -> None:
    collector = IngestCollector(
        video_sha256="a" * 64,
        source_path="samples/round.mkv",
        bet_map=(300, 100),
    )
    collector.add(
        make_observation(PERFECT_GRID),
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=WalletInfo(162398, 10571, 151827, "Wallet: 162,398 (+10,571)", 0.9),
        player=None,
        frame_time_sec=1.0,
    )

    with pytest.raises(BetMapMismatchError, match="2 non-BOOM bets but 1 non-BOOM games"):
        collector.result(frames_seen=1, boards_found=1)


def test_production_wallet_duplicate_prefers_a_recognized_header() -> None:
    collector = IngestCollector(
        video_sha256="a" * 64,
        source_path="samples/round.mkv",
        bet_map=(1000,),
    )
    collector.add(
        make_observation(PERFECT_GRID, confidence=0.8),
        header=header(IngestEndReason.UNKNOWN, confidence=0.4),
        wallet=wallet(12606, 131),
        player=None,
        frame_time_sec=60.55,
    )
    collector.add(
        make_observation(PERFECT_GRID_2, confidence=0.9),
        header=header(IngestEndReason.PERFECT_CLEAR, confidence=0.95),
        wallet=wallet(12606, 131),
        player=None,
        frame_time_sec=60.70,
    )

    result = collector.result(frames_seen=2, boards_found=2)

    assert collector.duplicates == 1
    assert len(result.games) == 1
    assert result.games[0].bet == 1000
    assert result.games[0].provenance.frame_time_sec == 60.70
    assert result.warnings == []


def test_production_wallet_duplicate_warns_on_conflicting_headers() -> None:
    collector = IngestCollector(
        video_sha256="a" * 64,
        source_path="samples/round.mkv",
        bet_map=(1000,),
    )
    collector.add(
        make_observation(CASH_GRID, confidence=0.8),
        header=header(IngestEndReason.CASH_OUT, confidence=0.5),
        wallet=wallet(12606, 131),
        player=None,
        frame_time_sec=71.95,
    )
    collector.add(
        make_observation(PERFECT_GRID, confidence=0.8),
        header=header(IngestEndReason.PERFECT_CLEAR, confidence=0.95),
        wallet=wallet(12606, 131),
        player=None,
        frame_time_sec=72.10,
    )

    result = collector.result(frames_seen=2, boards_found=2)

    assert collector.duplicates == 1
    assert len(result.games) == 1
    assert result.games[0].provenance.frame_time_sec == 72.10
    assert all(cell.state is not CellState.POST_LOSS for cell in result.games[0].board.cells)
    assert any("headers conflict" in warning for warning in result.warnings)


def test_production_wallet_duplicate_does_not_collapse_outside_the_window() -> None:
    collector = IngestCollector(
        video_sha256="a" * 64,
        source_path="samples/round.mkv",
        bet_map=(1000, 1000),
    )
    collector.add(
        make_observation(PERFECT_GRID),
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=wallet(162398, 10571),
        player=None,
        frame_time_sec=1.0,
    )
    collector.add(
        make_observation(PERFECT_GRID_2),
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=wallet(162398, 10571),
        player=None,
        frame_time_sec=4.0,
    )

    result = collector.result(frames_seen=2, boards_found=2)

    assert collector.duplicates == 0
    assert [game.provenance.frame_time_sec for game in result.games] == [1.0, 4.0]
    assert [game.bet for game in result.games] == [1000, 1000]


def test_production_wallet_duplicate_collapses_adjacent_bombs() -> None:
    collector = IngestCollector(
        video_sha256="a" * 64,
        source_path="samples/round.mkv",
        bet_map=(),
    )
    collector.add(
        make_observation(BOOM_GRID),
        header=header(IngestEndReason.BOMB),
        wallet=wallet(176037, -2500),
        player=None,
        frame_time_sec=55.75,
    )
    collector.add(
        make_observation(BOOM_GRID_2),
        header=header(IngestEndReason.BOMB),
        wallet=wallet(176037, -2500),
        player=None,
        frame_time_sec=55.90,
    )

    result = collector.result(frames_seen=2, boards_found=2)

    assert collector.duplicates == 1
    assert len(result.games) == 1
    assert result.games[0].outcome is GameOutcome.LOSS
    assert result.games[0].bet == 2500
    assert result.games[0].payout == 0


def test_legacy_dedup_does_not_collapse_matching_wallets() -> None:
    collector = IngestCollector(video_sha256="a" * 64, source_path="samples/round.mkv")
    collector.add(
        make_observation(PERFECT_GRID),
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=wallet(1500, 500),
        player=None,
        frame_time_sec=1.0,
    )
    collector.add(
        make_observation(PERFECT_GRID_2),
        header=header(IngestEndReason.PERFECT_CLEAR),
        wallet=wallet(1500, 500),
        player=None,
        frame_time_sec=1.3,
    )

    result = collector.result(frames_seen=2, boards_found=2)

    assert collector.duplicates == 0
    assert len(result.games) == 2
