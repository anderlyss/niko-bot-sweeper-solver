from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from niko_sweeper.config import Settings
from niko_sweeper.domain.board import Board, Cell, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind, RewardType
from niko_sweeper.domain.game import Game, Provenance
from niko_sweeper.ui.analytics_service import (
    AnalyticsRequest,
    AnalyticsService,
    AnalyticsSnapshot,
)
from niko_sweeper.ui.app_context import AppContext

type BoardFactory = Callable[..., Board]
type GameFactory = Callable[..., Game]

_ANALYTICS_BET = Decimal("1000")
_ANALYTICS_BASE = Decimal("-0.10")
_ANALYTICS_BAG = Decimal("0.05")
_ANALYTICS_DIAMOND = Decimal("1.18")
_ANALYTICS_PERFECT = Decimal("0.30")
_ANALYTICS_MINE9 = Decimal("0.40")

_MINE_PATTERNS: tuple[frozenset[tuple[int, int]], ...] = (
    frozenset({(0, 0), (2, 0), (1, 1), (3, 1), (0, 2), (2, 2), (1, 3), (3, 3)}),
    frozenset({(1, 0), (3, 0), (0, 1), (2, 1), (1, 2), (3, 2), (0, 3), (2, 3)}),
    frozenset({(0, 6), (2, 6), (1, 5), (3, 5), (0, 4), (2, 4), (1, 3), (3, 3)}),
    frozenset({(0, 0), (1, 1), (2, 2), (3, 3), (0, 4), (1, 5), (2, 6), (0, 2)}),
)
_NINE_MINE_EXTRAS = ((1, 6), (2, 6), (2, 2), (3, 6))


def _coord(col: int, row: int):
    return next(coord for coord in all_coords() if coord.col == col and coord.row == row)


def _build_mixed_board(
    mines: frozenset[tuple[int, int]],
    *,
    opened: int,
    diamonds: int,
) -> Board:
    bomb_coords = {_coord(col, row) for col, row in mines}
    safe_coords = [coord for coord in all_coords() if coord not in bomb_coords]
    if not 0 <= opened <= len(safe_coords):
        raise ValueError("opened count does not fit the safe cells")
    if not 0 <= diamonds <= opened:
        raise ValueError("diamond count must fit the opened cells")

    opened_coords = set(safe_coords[:opened])
    diamond_coords = set(safe_coords[:diamonds])
    cells: list[Cell] = []
    for coord in all_coords():
        if coord in bomb_coords:
            cells.append(Cell(coord=coord, state=CellState.BOMB))
        elif coord in opened_coords:
            reward = RewardType.DIAMOND if coord in diamond_coords else RewardType.MONEY_BAG
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=0,
                    reward=reward,
                )
            )
        else:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.POST_LOSS,
                    adjacent_mines=0,
                    reward=RewardType.MONEY_BAG,
                )
            )
    return Board(cells=cells)


def _analytics_payout(
    *,
    bags: int,
    diamonds: int,
    perfect: bool,
    mine_count: int,
) -> Decimal:
    ratio = (
        _ANALYTICS_BASE
        + _ANALYTICS_BAG * (Decimal(bags) + _ANALYTICS_DIAMOND * Decimal(diamonds))
        + _ANALYTICS_PERFECT * Decimal(int(perfect))
        + _ANALYTICS_MINE9 * Decimal(int(mine_count == 9))
    )
    return max(Decimal(0), _ANALYTICS_BET * ratio).quantize(Decimal("0.01"))


def _analytics_games() -> list[Game]:
    wins = (
        (0, 0, 4, 1),
        (1, 1, 5, 2),
        (2, 0, 6, 2),
        (3, 1, 7, 3),
        (0, 0, 20, 5),
        (1, 1, 19, 4),
        (3, 1, 8, 3),
        (2, 0, 10, 2),
    )
    losses = (
        (0, 0, 2, 1),
        (1, 1, 3, 0),
        (2, 0, 1, 0),
        (3, 1, 4, 2),
        (0, 0, 5, 1),
        (1, 1, 2, 1),
        (3, 1, 3, 2),
        (2, 0, 0, 0),
    )

    games: list[Game] = []
    created = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
    for pattern_index, extra, opened, diamonds in wins:
        mines = _MINE_PATTERNS[pattern_index]
        if extra:
            mines = mines | {_NINE_MINE_EXTRAS[pattern_index]}
        mine_count = len(mines)
        bags = opened - diamonds
        perfect = opened == 28 - mine_count
        games.append(
            Game(
                player="analytics",
                bet=_ANALYTICS_BET,
                payout=_analytics_payout(
                    bags=bags,
                    diamonds=diamonds,
                    perfect=perfect,
                    mine_count=mine_count,
                ),
                payout_kind=PayoutKind.GROSS,
                outcome=GameOutcome.WIN,
                board=_build_mixed_board(mines, opened=opened, diamonds=diamonds),
                provenance=Provenance(reviewed_by_user=True),
                confidence=0.95,
                created_at=created + timedelta(minutes=len(games)),
            )
        )
    for pattern_index, extra, opened, diamonds in losses:
        mines = _MINE_PATTERNS[pattern_index]
        if extra:
            mines = mines | {_NINE_MINE_EXTRAS[pattern_index]}
        games.append(
            Game(
                player="analytics",
                bet=_ANALYTICS_BET,
                payout=Decimal(0),
                payout_kind=PayoutKind.GROSS,
                outcome=GameOutcome.LOSS,
                board=_build_mixed_board(mines, opened=opened, diamonds=diamonds),
                provenance=Provenance(reviewed_by_user=True),
                confidence=0.95,
                created_at=created + timedelta(minutes=len(games)),
            )
        )
    return games


def _build_board(
    *,
    bombs: int = 8,
    revealed: int = 0,
    reward: RewardType = RewardType.MONEY_BAG,
    number: int | None = 0,
) -> Board:
    coords = all_coords()
    bomb_coords = set(coords[:bombs])
    safe_coords = [coord for coord in coords if coord not in bomb_coords]
    if not 0 <= revealed <= len(safe_coords):
        raise ValueError("revealed count does not fit the safe cells")
    revealed_coords = set(safe_coords[:revealed])
    cells = []
    for coord in coords:
        if coord in bomb_coords:
            cells.append(Cell(coord=coord, state=CellState.BOMB))
        elif coord in revealed_coords:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=number,
                    reward=reward,
                )
            )
        else:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.POST_LOSS,
                    adjacent_mines=number,
                    reward=reward,
                )
            )
    return Board(cells=cells)


@pytest.fixture
def app_context(tmp_path: Path) -> Iterator[AppContext]:
    data_dir = tmp_path / "data"
    settings = Settings(
        _env_file=None,
        data_dir=data_dir,
        database_url=f"sqlite:///{data_dir / 'niko.db'}",
    )
    context = AppContext(settings)
    try:
        yield context
    finally:
        context.dispose()


@pytest.fixture
def board_factory() -> BoardFactory:
    return _build_board


@pytest.fixture
def game_factory(board_factory: BoardFactory) -> GameFactory:
    def build(**overrides: object) -> Game:
        values: dict[str, object] = {
            "player": "alice",
            "bet": Decimal("100.00"),
            "payout": Decimal("50.00"),
            "payout_kind": PayoutKind.GROSS,
            "outcome": GameOutcome.LOSS,
            "board": board_factory(),
            "provenance": Provenance(),
            "confidence": 0.5,
            "notes": None,
            "created_at": datetime(2024, 1, 1, 12, 0, tzinfo=UTC),
        }
        values.update(overrides)
        return Game(**values)

    return build


@pytest.fixture
def seeded_context(app_context: AppContext, game_factory: GameFactory) -> AppContext:
    app_context.init_db()
    with app_context.repository() as repository:
        repository.add_game(
            game_factory(
                player="alice",
                confidence=0.40,
                created_at=datetime(2024, 1, 1, 12, 0, tzinfo=UTC),
            )
        )
        repository.add_game(
            game_factory(
                player="bob",
                confidence=0.95,
                payout=Decimal("180.00"),
                outcome=GameOutcome.WIN,
                board=_build_board(bombs=8, revealed=20),
                created_at=datetime(2024, 1, 2, 12, 0, tzinfo=UTC),
            )
        )
    return app_context


@pytest.fixture
def analytics_context(app_context: AppContext) -> AppContext:
    app_context.init_db()
    with app_context.repository() as repository:
        for game in _analytics_games():
            repository.add_game(game)
    return app_context


@pytest.fixture(scope="session")
def analytics_snapshot(tmp_path_factory: pytest.TempPathFactory) -> AnalyticsSnapshot:
    data_dir = tmp_path_factory.mktemp("analytics-snapshot") / "data"
    settings = Settings(
        _env_file=None,
        data_dir=data_dir,
        database_url=f"sqlite:///{data_dir / 'niko.db'}",
    )
    context = AppContext(settings)
    try:
        context.init_db()
        with context.repository() as repository:
            for game in _analytics_games():
                repository.add_game(game)
        service = AnalyticsService(context)
        return service.run(
            AnalyticsRequest(games_per_hour=20, simulations=30, seed=7),
        )
    finally:
        context.dispose()
