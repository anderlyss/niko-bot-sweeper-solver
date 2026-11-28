"""Board geometry, cells, and deterministic serialization."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from niko_sweeper.domain.enums import CellState, RewardType

BOARD_COLS = 4
BOARD_ROWS = 7
CELL_COUNT = BOARD_COLS * BOARD_ROWS


class CellCoord(BaseModel):
    """Zero-based coordinates of a cell, with ``col`` in ``0..3`` and ``row`` in ``0..6``.

    Bounds are enforced by :class:`Board`; constructing a coordinate outside the grid is
    allowed so that the board can report the offending coordinate.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    col: int
    row: int

    @property
    def index(self) -> int:
        """Return the row-major index ``row * BOARD_COLS + col``."""
        return self.row * BOARD_COLS + self.col


class Cell(BaseModel):
    """One cell with its visibility state, adjacent-mine count, and reward."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    coord: CellCoord
    state: CellState
    adjacent_mines: int | None = Field(default=None, ge=0, le=4)
    reward: RewardType | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_state_invariants(self) -> Self:
        if self.state is CellState.BOMB:
            if self.adjacent_mines is not None or self.reward is not None:
                raise ValueError(
                    f"bomb cell at ({self.coord.col}, {self.coord.row}) must not carry "
                    "a number or reward"
                )
        elif self.state in (CellState.REVEALED, CellState.POST_LOSS) and (
            self.adjacent_mines is None or self.reward is None
        ):
            raise ValueError(
                f"{self.state.value} cell at ({self.coord.col}, {self.coord.row}) "
                "requires adjacent_mines and reward"
            )
        elif self.state is CellState.HIDDEN and (
            self.adjacent_mines is not None or self.reward is not None
        ):
            raise ValueError(
                f"hidden cell at ({self.coord.col}, {self.coord.row}) must not carry "
                "a number or reward"
            )
        return self


def all_coords() -> tuple[CellCoord, ...]:
    """Return every board coordinate in row-major order."""
    return tuple(
        CellCoord(col=col, row=row) for row in range(BOARD_ROWS) for col in range(BOARD_COLS)
    )


class Board(BaseModel):
    """A complete 4x7 board.

    Construction accepts cells in any order and stores them in row-major order, so JSON
    serialization and storage are deterministic.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cells: tuple[Cell, ...]

    @field_validator("cells", mode="before")
    @classmethod
    def _coerce_cells(cls, value: object) -> object:
        if isinstance(value, list | tuple):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _validate_and_order(self) -> Self:
        if len(self.cells) != CELL_COUNT:
            raise ValueError(f"board must contain exactly {CELL_COUNT} cells")

        seen: set[CellCoord] = set()
        for cell in self.cells:
            coord = cell.coord
            if not (0 <= coord.col < BOARD_COLS and 0 <= coord.row < BOARD_ROWS):
                raise ValueError(f"cell coordinate ({coord.col}, {coord.row}) is outside the board")
            if coord in seen:
                raise ValueError(f"duplicate cell coordinate ({coord.col}, {coord.row})")
            seen.add(coord)

        if len(seen) != CELL_COUNT:
            missing = set(all_coords()) - seen
            raise ValueError(
                f"board is missing coordinates: {sorted(missing, key=lambda c: c.index)}"
            )

        ordered = tuple(sorted(self.cells, key=lambda cell: cell.coord.index))
        object.__setattr__(self, "cells", ordered)
        return self

    def get_cell(self, coord: CellCoord) -> Cell:
        """Return the cell at ``coord``.

        Raises:
            KeyError: If the coordinate is outside the board.
        """
        if not (0 <= coord.col < BOARD_COLS and 0 <= coord.row < BOARD_ROWS):
            raise KeyError(f"coordinate ({coord.col}, {coord.row}) is outside the board")
        return self.cells[coord.index]

    def neighbors(self, coord: CellCoord) -> tuple[CellCoord, ...]:
        """Return orthogonal in-bounds neighbors in row-major order.

        Raises:
            KeyError: If ``coord`` is outside the board.
        """
        if not (0 <= coord.col < BOARD_COLS and 0 <= coord.row < BOARD_ROWS):
            raise KeyError(f"coordinate ({coord.col}, {coord.row}) is outside the board")

        result: list[CellCoord] = []
        for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            ncol = coord.col + dcol
            nrow = coord.row + drow
            if 0 <= ncol < BOARD_COLS and 0 <= nrow < BOARD_ROWS:
                result.append(CellCoord(col=ncol, row=nrow))
        return tuple(sorted(result, key=lambda c: c.index))

    def neighbor_count(self, coord: CellCoord) -> int:
        """Return 2 (corner), 3 (edge), or 4 (interior) for ``coord``."""
        return len(self.neighbors(coord))

    def to_json(self) -> str:
        """Serialize to deterministic row-major JSON."""
        return self.model_dump_json()

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Parse a board previously produced by :meth:`to_json`."""
        return cls.model_validate_json(payload)
