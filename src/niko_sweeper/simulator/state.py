"""Mutable round state with flood fill, cash-out, and perfect-clear accounting."""

from __future__ import annotations

from collections import deque
from decimal import Decimal

from niko_sweeper.domain.board import (
    BOARD_COLS,
    BOARD_ROWS,
    CELL_COUNT,
    Board,
    Cell,
    CellCoord,
    all_coords,
)
from niko_sweeper.domain.enums import CellState
from niko_sweeper.domain.game import MAX_BET, MIN_BET
from niko_sweeper.simulator.types import (
    EndReason,
    FirstClickMode,
    GeneratedRound,
    RewardPayoutConfig,
)


def _neighbors(coord: CellCoord) -> tuple[CellCoord, ...]:
    result: list[CellCoord] = []
    for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS:
            result.append(CellCoord(col=col, row=row))
    return tuple(sorted(result, key=lambda candidate: candidate.index))


class RoundState:
    """One round in progress: hidden cells, opened cells, and accumulated rewards.

    The constructor performs the first click, which is always safe. Cash-out is only legal
    after the round has begun and before it ends; a bomb or a perfect clear ends it
    automatically. Mines are never exposed through :meth:`to_solver_board`.
    """

    def __init__(
        self,
        generated: GeneratedRound,
        reward_config: RewardPayoutConfig,
        bet: Decimal,
        first_click_mode: FirstClickMode = FirstClickMode.SINGLE,
    ) -> None:
        if not isinstance(bet, Decimal):
            raise TypeError("bet must be a Decimal")
        if not bet.is_finite() or bet < MIN_BET or bet > MAX_BET:
            raise ValueError(f"bet must be between {MIN_BET} and {MAX_BET}")

        self.generated = generated
        self.reward_config = reward_config
        self.bet = bet
        self._first_click_mode = first_click_mode
        self._all_coords = all_coords()
        self._all_coords_set = frozenset(self._all_coords)
        self._opened: set[CellCoord] = set()
        self._accumulated = Decimal(0)
        self._is_over = False
        self._end_reason: EndReason | None = None
        self._perfect_clear = False
        self._clicks = 1

        self._open_safe(generated.first_click)
        if first_click_mode is FirstClickMode.CLEAR_SET:
            for coord in sorted(generated.clear_cells, key=lambda cell: cell.index):
                if coord not in self._opened:
                    self._open_safe(coord)
        self._check_perfect_clear()

    @property
    def is_over(self) -> bool:
        """Return whether the round has ended."""
        return self._is_over

    @property
    def end_reason(self) -> EndReason | None:
        """Return how the round ended, or ``None`` while it is still running."""
        return self._end_reason

    @property
    def accumulated(self) -> Decimal:
        """Return the rewards collected so far."""
        return self._accumulated

    @property
    def cash_out_value(self) -> Decimal:
        """Return what cashing out right now would pay.

        This includes the per-bet base and the nine-mine bonus and is clamped at zero, since a
        cash-out never returns a negative amount. Unlike :attr:`payout`, it is defined while the
        round is still running.
        """
        gross = (
            self.reward_config.base_value(self.bet)
            + self.reward_config.mine_count_bonus(self.bet, self.generated.mine_count)
            + self._accumulated
        )
        return max(Decimal(0), gross)

    @property
    def opened_cells(self) -> int:
        """Return the number of opened cells, including flood-filled cells."""
        return len(self._opened)

    @property
    def hidden_cells(self) -> tuple[CellCoord, ...]:
        """Return still-hidden coordinates in row-major order."""
        return tuple(coord for coord in self._all_coords if coord not in self._opened)

    @property
    def total_safe_cells(self) -> int:
        """Return the number of non-mine cells on the generated board."""
        return CELL_COUNT - self.generated.mine_count

    @property
    def safe_cell_count(self) -> int:
        """Alias for :attr:`total_safe_cells`."""
        return self.total_safe_cells

    @property
    def perfect_clear(self) -> bool:
        """Return whether every safe cell was opened."""
        return self._perfect_clear

    @property
    def clicks(self) -> int:
        """Return the number of player clicks, including the first click and a bomb click."""
        return self._clicks

    @property
    def payout(self) -> Decimal:
        """Return the final payout. Only valid once the round has ended.

        Raises:
            RuntimeError: If the round is still running.
        """
        if not self._is_over or self._end_reason is None:
            raise RuntimeError("payout is only defined after the round ends")
        if self._end_reason is EndReason.BOMB:
            return Decimal(0)
        base = self.reward_config.base_value(self.bet) + self.reward_config.mine_count_bonus(
            self.bet, self.generated.mine_count
        )
        if self._end_reason is EndReason.PERFECT_CLEAR:
            gross = base + self._accumulated + self.reward_config.perfect_clear_bonus(self.bet)
            return max(Decimal(0), gross)
        return self.cash_out_value

    @property
    def net(self) -> Decimal:
        """Return ``payout - bet``. Only valid once the round has ended."""
        return self.payout - self.bet

    def reveal(self, coord: CellCoord) -> None:
        """Click ``coord``: open it safely or end the round on a bomb.

        Raises:
            RuntimeError: If the round is already over.
            KeyError: If the coordinate is outside the board.
            ValueError: If the cell is already open.
        """
        if self._is_over:
            raise RuntimeError("cannot reveal a cell after the round ended")
        if coord not in self._all_coords_set:
            raise KeyError(f"coordinate ({coord.col}, {coord.row}) is outside the board")
        if coord in self._opened:
            raise ValueError(f"cell ({coord.col}, {coord.row}) is already revealed")

        self._clicks += 1
        if coord in self.generated.mines:
            self._is_over = True
            self._end_reason = EndReason.BOMB
            return

        self._open_safe(coord)
        self._check_perfect_clear()

    def cash_out(self) -> None:
        """End the round voluntarily and pay the accumulated rewards.

        Raises:
            RuntimeError: If the round is already over.
        """
        if self._is_over:
            raise RuntimeError("cannot cash out after the round ended")
        self._is_over = True
        self._end_reason = EndReason.CASH_OUT

    def to_solver_board(self) -> Board:
        """Return a board with opened safe cells revealed and every other cell hidden.

        Mines are always represented as hidden cells so that a caller holding a live state
        cannot accidentally use this board to look them up.
        """
        cells: list[Cell] = []
        for coord in self._all_coords:
            if coord in self._opened:
                cells.append(
                    Cell(
                        coord=coord,
                        state=CellState.REVEALED,
                        adjacent_mines=self._adjacent_mines(coord),
                        reward=self.generated.rewards[coord],
                    )
                )
            else:
                cells.append(Cell(coord=coord, state=CellState.HIDDEN))
        return Board(cells=tuple(cells))

    def _adjacent_mines(self, coord: CellCoord) -> int:
        return sum(neighbor in self.generated.mines for neighbor in _neighbors(coord))

    def _add_reward(self, coord: CellCoord) -> None:
        reward = self.generated.rewards[coord]
        self._accumulated += self.reward_config.reward_value(reward, self.bet)

    def _open_safe(self, coord: CellCoord) -> None:
        if coord in self._opened:
            return
        if coord in self.generated.mines:
            raise ValueError("internal error: attempted to open a mine as safe")

        self._opened.add(coord)
        self._add_reward(coord)
        if self._adjacent_mines(coord) != 0:
            return

        queue: deque[CellCoord] = deque([coord])
        while queue:
            current = queue.popleft()
            for neighbor in _neighbors(current):
                if neighbor in self.generated.mines or neighbor in self._opened:
                    continue
                self._opened.add(neighbor)
                self._add_reward(neighbor)
                if self._adjacent_mines(neighbor) == 0:
                    queue.append(neighbor)

    def _check_perfect_clear(self) -> None:
        if len(self._opened) == self.total_safe_cells:
            self._is_over = True
            self._end_reason = EndReason.PERFECT_CLEAR
            self._perfect_clear = True
