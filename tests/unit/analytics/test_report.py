import json
import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from niko_sweeper.analytics.dataset import (
    dataset_fingerprint,
    load_games,
    load_games_from_db,
    load_games_from_jsonl,
)
from niko_sweeper.analytics.features import FeatureDataset, GameEndReason
from niko_sweeper.analytics.generator_fitting import ObservedBoard
from niko_sweeper.analytics.payout import fit_payout_models
from niko_sweeper.analytics.profitability import RewardFeatureMode
from niko_sweeper.analytics.report import (
    ReportConfig,
    _generator_section,
    _payout_chart_pairs,
    build_report,
)
from niko_sweeper.domain.board import CELL_COUNT, Board, Cell, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind, RewardType
from niko_sweeper.domain.game import Game
from niko_sweeper.simulator import (
    GeneratorConfig,
    GeneratorHypothesis,
    RewardPayoutConfig,
    generate_round,
)
from niko_sweeper.storage import Repository, create_engine, init_db, session_scope

KNOWN_REWARDS = RewardPayoutConfig(
    base_fixed=Decimal("0"),
    base_bet_fraction=Decimal("-0.2"),
    bag_fixed=Decimal("0"),
    bag_bet_fraction=Decimal("0.1"),
    diamond_multiplier=Decimal("1.18"),
    diamond_probability=0.1,
    perfect_clear_bonus_fixed=Decimal("0"),
    perfect_clear_bonus_bet_fraction=Decimal("0.3"),
    mine_count_9_bonus_fixed=Decimal("0"),
    mine_count_9_bonus_bet_fraction=Decimal("0.35"),
)
START = datetime(2024, 1, 1, tzinfo=UTC)


def build_board(
    *,
    bombs: int = 0,
    revealed_bags: int = 0,
    revealed_diamonds: int = 0,
    post_loss: int = 0,
) -> Board:
    coords = list(all_coords())
    cells: list[Cell] = []
    index = 0
    for _ in range(bombs):
        cells.append(Cell(coord=coords[index], state=CellState.BOMB))
        index += 1
    for reward, count in (
        (RewardType.MONEY_BAG, revealed_bags),
        (RewardType.DIAMOND, revealed_diamonds),
    ):
        for _ in range(count):
            cells.append(
                Cell(
                    coord=coords[index],
                    state=CellState.REVEALED,
                    adjacent_mines=0,
                    reward=reward,
                )
            )
            index += 1
    for _ in range(post_loss):
        cells.append(
            Cell(
                coord=coords[index],
                state=CellState.POST_LOSS,
                adjacent_mines=0,
                reward=RewardType.MONEY_BAG,
            )
        )
        index += 1
    while index < CELL_COUNT:
        cells.append(Cell(coord=coords[index], state=CellState.HIDDEN))
        index += 1
    return Board(cells=tuple(cells))


def make_win_game(
    index: int,
    *,
    with_payout: bool = True,
    bet: Decimal | None = None,
    mine_count: int | None = None,
) -> Game:
    if mine_count is None:
        mine_count = 8 if index % 2 == 0 else 9
    total_safe = CELL_COUNT - mine_count
    perfect = index % 3 == 0
    opened_safe = total_safe if perfect else min(6 + 2 * index, total_safe - 1)
    diamonds = min(1 + index % 4, opened_safe)
    bags = opened_safe - diamonds
    bet_value = Decimal(100 + 50 * index) if bet is None else bet
    payout: Decimal | None = None
    payout_kind = PayoutKind.UNKNOWN
    if with_payout:
        payout = (
            KNOWN_REWARDS.base_value(bet_value)
            + KNOWN_REWARDS.mine_count_bonus(bet_value, mine_count)
            + bags * KNOWN_REWARDS.bag_value(bet_value)
            + diamonds * KNOWN_REWARDS.diamond_value(bet_value)
        )
        if perfect:
            payout += KNOWN_REWARDS.perfect_clear_bonus(bet_value)
        payout = max(Decimal(0), payout)
        payout_kind = PayoutKind.GROSS
    return Game(
        bet=bet_value,
        payout=payout,
        payout_kind=payout_kind,
        outcome=GameOutcome.WIN,
        mine_count=mine_count,
        board=build_board(revealed_bags=bags, revealed_diamonds=diamonds),
        created_at=START + timedelta(minutes=index),
    )


def make_loss_game(index: int, *, with_payout: bool = True) -> Game:
    payout = Decimal("0") if with_payout else None
    return Game(
        bet=Decimal("100"),
        payout=payout,
        payout_kind=PayoutKind.GROSS if with_payout else PayoutKind.UNKNOWN,
        outcome=GameOutcome.LOSS,
        board=build_board(bombs=8, post_loss=4),
        created_at=START + timedelta(minutes=index),
    )


def make_win_game_with_bombs(index: int) -> Game:
    return Game(
        bet=Decimal("100"),
        payout=Decimal("0"),
        payout_kind=PayoutKind.GROSS,
        outcome=GameOutcome.WIN,
        board=build_board(bombs=8, revealed_bags=20),
        created_at=START + timedelta(minutes=index),
    )


def synthetic_games(*, with_payout: bool = True) -> list[Game]:
    games = [make_win_game(index, with_payout=with_payout) for index in range(8)]
    games += [
        make_loss_game(20, with_payout=with_payout),
        make_loss_game(21, with_payout=with_payout),
    ]
    return games


def test_build_report_writes_markdown_charts_and_manifest(tmp_path: Path) -> None:
    games = synthetic_games()
    config = ReportConfig(
        out_dir=tmp_path / "report",
        games_per_hour=20,
        simulations=10,
        seed=3,
        generator_simulations=10,
    )

    result = build_report(games, config)
    markdown = result.markdown_path.read_text(encoding="utf-8")

    assert result.markdown_path.is_file()
    assert result.manifest_path.is_file()
    assert len(result.chart_paths) == 4
    for chart in result.chart_paths:
        assert chart.is_file()
        assert chart.stat().st_size > 0
    for section in (
        "## Executive summary",
        "## Dataset",
        "## Payout model",
        "## Generator hypotheses",
        "## Profitability",
        "## Assumptions and caveats",
    ):
        assert section in markdown
    assert "### Reward config (used for simulation)" in markdown
    assert "### OLS diagnostics (exploratory)" in markdown
    assert "Best payout model" not in markdown
    assert "| H4 |" in markdown
    for parameter in (
        "base_bet_fraction",
        "bag_bet_fraction",
        "diamond_multiplier",
        "diamond_probability",
        "perfect_clear_bonus_bet_fraction",
        "mine_count_9_bonus_bet_fraction",
        "MAE (payout space)",
    ):
        assert parameter in markdown

    assert any("excluded 2 bomb rows" in warning for warning in result.warnings)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert any("excluded 2 bomb rows" in warning for warning in manifest["warnings"])
    assert manifest["version"]
    assert manifest["generated_at"].endswith("Z")
    assert manifest["dataset_fingerprint"] == dataset_fingerprint(games)
    assert manifest["seed"] == 3
    assert manifest["config"]["games_per_hour"] == 20
    assert manifest["config"]["bet"] == "100"
    assert set(manifest["files"]) == {
        str(result.markdown_path),
        *(str(chart) for chart in result.chart_paths),
    }


def test_report_without_payouts_still_produces_warnings_and_markdown(tmp_path: Path) -> None:
    games = synthetic_games(with_payout=False)
    config = ReportConfig(out_dir=tmp_path / "no-payout", simulations=5, generator_simulations=5)

    result = build_report(games, config)

    assert result.markdown_path.is_file()
    assert result.manifest_path.is_file()
    assert any("no payout-known games" in warning for warning in result.warnings)
    assert any("no fitted reward config" in warning for warning in result.warnings)
    assert all(chart.is_file() for chart in result.chart_paths)


def test_load_games_from_jsonl_and_fingerprint_is_order_independent(tmp_path: Path) -> None:
    games = synthetic_games()
    path = tmp_path / "games.jsonl"
    path.write_text(
        "\n".join(game.model_dump_json() for game in games) + "\n",
        encoding="utf-8",
    )

    loaded = load_games_from_jsonl(path)

    assert [game.id for game in loaded] == [game.id for game in games]
    assert dataset_fingerprint(loaded) == dataset_fingerprint(list(reversed(games)))


def test_invalid_jsonl_reports_line_number(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(make_win_game(0).model_dump_json() + "\n{not-json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        load_games_from_jsonl(path)


def test_load_games_from_db_round_trips(tmp_path: Path) -> None:
    games = synthetic_games()
    path = tmp_path / "games.db"
    engine = create_engine(path)
    init_db(engine)
    with session_scope(engine) as session:
        repository = Repository(session)
        for game in games:
            repository.add_game(game)
    engine.dispose()

    loaded = load_games_from_db(path)

    assert [game.id for game in loaded] == [game.id for game in games]


def test_load_games_requires_exactly_one_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one source"):
        load_games(None, None)
    with pytest.raises(ValueError, match="exactly one source"):
        load_games(tmp_path / "a.jsonl", tmp_path / "a.db")


def test_payout_chart_pairs_exclude_bomb_rows() -> None:
    games = synthetic_games()
    dataset = FeatureDataset.from_games(games)
    payout = fit_payout_models(dataset)
    assert payout.best_model is not None
    best = next(candidate for candidate in payout.candidates if candidate.name == payout.best_model)

    pairs = _payout_chart_pairs(dataset, best)
    eligible = sum(
        1
        for game in dataset.games
        if game.payout_known
        and game.end_reason is not GameEndReason.BOMB
        and game.payout is not None
    )
    bombs_with_payout = sum(
        game.payout_known and game.end_reason is GameEndReason.BOMB for game in dataset.games
    )

    assert bombs_with_payout == 2
    assert len(pairs) == eligible == 8


def test_generator_section_uses_bomb_boards_from_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, list[ObservedBoard]] = {}

    def fake(boards: list[ObservedBoard], **_kwargs: object) -> SimpleNamespace:
        captured["boards"] = list(boards)
        return SimpleNamespace(
            warnings=[],
            candidates=[],
            conclusion="synthetic",
            best_hypothesis=None,
            selected_hypothesis=None,
            selection_reason="",
        )

    monkeypatch.setattr("niko_sweeper.analytics.report.compare_generator_hypotheses", fake)
    games = [make_win_game_with_bombs(0), make_loss_game(1), make_win_game(2)]
    warnings: list[str] = []

    report, _ = _generator_section(
        games,
        ReportConfig(out_dir=Path("/tmp/unused-generator-section")),
        warnings,
    )

    assert report is not None
    assert len(captured["boards"]) == 2
    assert any("skipped a board during generator fitting" in warning for warning in warnings)


def test_report_without_bomb_boards_skips_generator_fitting(tmp_path: Path) -> None:
    games = [make_win_game(index) for index in range(4)]
    config = ReportConfig(
        out_dir=tmp_path / "no-bombs",
        simulations=5,
        generator_simulations=5,
    )

    result = build_report(games, config)
    markdown = result.markdown_path.read_text(encoding="utf-8")

    assert any("no boards with bomb cells" in warning for warning in result.warnings)
    assert "Not enough boards with bomb cells" in markdown


def make_h2_loss_game(index: int) -> Game:
    rng = random.Random(900 + index)
    first_click = all_coords()[index % len(all_coords())]
    generated = generate_round(
        GeneratorConfig(hypothesis=GeneratorHypothesis.H2),
        first_click,
        rng,
    )
    cells = [
        Cell(coord=coord, state=CellState.BOMB)
        if coord in generated.mines
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in all_coords()
    ]
    return Game(
        bet=Decimal("100"),
        payout=Decimal("0"),
        payout_kind=PayoutKind.GROSS,
        outcome=GameOutcome.LOSS,
        board=Board(cells=tuple(cells)),
        created_at=START + timedelta(minutes=index),
    )


def _fake_h2_generator_report(*_args: object, **_kwargs: object) -> SimpleNamespace:
    return SimpleNamespace(
        warnings=[],
        candidates=[],
        conclusion="supports H2 for the synthetic dataset",
        best_hypothesis=GeneratorHypothesis.H2,
        selected_hypothesis=GeneratorHypothesis.H2,
        selection_reason="synthetic H2",
        era="legacy",
        soft_mine_edge_lambda=0.48,
        observed_summary=SimpleNamespace(safe_disconnected_rate=0.0),
    )


def test_report_default_uses_best_fitted_generator_hypothesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games = [make_win_game(index) for index in range(8)]
    games += [make_h2_loss_game(index) for index in range(6)]
    monkeypatch.setattr(
        "niko_sweeper.analytics.report.compare_generator_hypotheses",
        _fake_h2_generator_report,
    )
    config = ReportConfig(
        out_dir=tmp_path / "default-hypothesis",
        simulations=5,
        generator_simulations=5,
    )

    result = build_report(games, config)
    markdown = result.markdown_path.read_text(encoding="utf-8")

    assert any("selected hypothesis H2" in warning for warning in result.warnings)
    assert "generator hypothesis H2" in markdown


def test_report_explicit_hypothesis_overrides_fitted_best(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games = [make_win_game(index) for index in range(8)]
    games += [make_h2_loss_game(index) for index in range(6)]
    monkeypatch.setattr(
        "niko_sweeper.analytics.report.compare_generator_hypotheses",
        _fake_h2_generator_report,
    )
    config = ReportConfig(
        out_dir=tmp_path / "explicit-hypothesis",
        simulations=5,
        generator_simulations=5,
        generator_hypothesis=GeneratorHypothesis.H1,
    )

    result = build_report(games, config)
    markdown = result.markdown_path.read_text(encoding="utf-8")

    assert not any("best-fitting hypothesis" in warning for warning in result.warnings)
    assert "generator hypothesis H1" in markdown


def test_report_default_bet_is_observed_mode(tmp_path: Path) -> None:
    games = [make_win_game(index, bet=Decimal("25000")) for index in range(6)]
    games += [
        make_win_game(6, bet=Decimal("1000")),
        make_win_game(7, bet=Decimal("30000")),
    ]
    config = ReportConfig(
        out_dir=tmp_path / "default-bet",
        simulations=5,
        generator_simulations=5,
    )

    result = build_report(games, config)
    markdown = result.markdown_path.read_text(encoding="utf-8")
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert any(
        "bet not provided; using observed modal bet 25000" in warning for warning in result.warnings
    )
    assert "Bet: 25000" in markdown
    assert manifest["config"]["bet"] == "25000"
    assert config.bet is None


def test_report_explicit_bet_overrides_observed_mode(tmp_path: Path) -> None:
    games = [make_win_game(index, bet=Decimal("25000")) for index in range(6)]
    config = ReportConfig(
        out_dir=tmp_path / "explicit-bet",
        bet=Decimal("1000"),
        simulations=5,
        generator_simulations=5,
    )

    result = build_report(games, config)
    markdown = result.markdown_path.read_text(encoding="utf-8")
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert not any("bet not provided" in warning for warning in result.warnings)
    assert "Bet: 1000" in markdown
    assert manifest["config"]["bet"] == "1000"


def test_report_default_bet_tie_uses_median(tmp_path: Path) -> None:
    bets = (Decimal("1000"), Decimal("1000"), Decimal("5000"), Decimal("5000"))
    games = [make_win_game(index, bet=bet) for index, bet in enumerate(bets)]
    config = ReportConfig(
        out_dir=tmp_path / "tied-bet",
        simulations=5,
        generator_simulations=5,
    )

    result = build_report(games, config)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert any("using observed modal bet 3000" in warning for warning in result.warnings)
    assert manifest["config"]["bet"] == "3000"


def test_build_report_all8_payout_mode(tmp_path: Path) -> None:
    games = [make_win_game(index, mine_count=8) for index in range(8)]
    games += [make_loss_game(20)]
    config = ReportConfig(
        out_dir=tmp_path / "all8-report",
        simulations=5,
        seed=3,
        generator_simulations=5,
        payout_mode=RewardFeatureMode.ALL8,
    )

    result = build_report(games, config)
    markdown = result.markdown_path.read_text(encoding="utf-8")
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert "Feature mode: `all8`" in markdown
    assert "Diamond multiplier comparison" in markdown
    assert "Diamond-probability audit:" in markdown
    assert "all safe cells:" in markdown
    assert "opened cells (secondary):" in markdown
    assert "mine_count_9_bonus_bet_fraction | 0" in markdown
    assert manifest["config"]["payout_mode"] == "all8"


def test_build_report_mixed_payout_mode(tmp_path: Path) -> None:
    games = [make_win_game(index) for index in range(8)]
    games += [make_loss_game(20)]
    config = ReportConfig(
        out_dir=tmp_path / "mixed-report",
        simulations=5,
        seed=3,
        generator_simulations=5,
        payout_mode=RewardFeatureMode.MIXED,
    )

    result = build_report(games, config)
    markdown = result.markdown_path.read_text(encoding="utf-8")
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert "Feature mode: `mixed`" in markdown
    assert "Nine-mine coefficient diagnostic" in markdown
    assert "Diamond multiplier comparison" in markdown
    assert "Diamond-probability audit:" in markdown
    assert manifest["config"]["payout_mode"] == "mixed"
