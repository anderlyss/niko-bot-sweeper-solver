from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from niko_sweeper.config import Settings
from niko_sweeper.domain.board import Board, Cell, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind, RewardType
from niko_sweeper.domain.game import Game, Provenance
from niko_sweeper.ui.app_context import AppContext

type BoardFactory = Callable[..., Board]
type GameFactory = Callable[..., Game]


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
