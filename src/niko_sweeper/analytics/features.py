"""Game-derived features used by payout fitting and aggregate analytics.

Features are computed from the immutable :class:`~niko_sweeper.domain.game.Game` record.
Money stays :class:`~decimal.Decimal` throughout this module; the dataframe conversion is the
only place where money becomes ``float``, because statistical models need numeric arrays.
Storage and the domain continue to hold exact decimal strings.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from decimal import Decimal
from enum import StrEnum
from typing import Any, Self
from uuid import UUID

import pandas as pd  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from niko_sweeper.domain.board import CELL_COUNT
from niko_sweeper.domain.enums import CellState, GameOutcome, RewardType
from niko_sweeper.domain.game import MINE_COUNTS, Game


class GameEndReason(StrEnum):
    """How a round ended, as inferred from the observed board and outcome."""

    BOMB = "bomb"
    CASH_OUT = "cash_out"
    PERFECT_CLEAR = "perfect_clear"
    UNKNOWN = "unknown"


def _reject_float_money(value: object) -> object:
    if isinstance(value, float):
        raise ValueError("money must be a Decimal or a decimal string, never a float")
    return value


class GameFeatures(BaseModel):
    """Analysis features derived from one game record.

    ``opened_safe`` counts only :attr:`~niko_sweeper.domain.enums.CellState.REVEALED` cells.
    :attr:`~niko_sweeper.domain.enums.CellState.POST_LOSS` cells are counted separately and
    never contribute to opened cells, bags, or diamonds, because the player did not collect
    them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    game_id: UUID
    player: str | None = None
    bet: Decimal
    payout: Decimal | None = None
    net: Decimal | None = None
    outcome: GameOutcome
    end_reason: GameEndReason
    perfect_clear: bool
    mine_count: int | None = None
    opened_safe: int = Field(ge=0, le=CELL_COUNT)
    post_loss_safe: int = Field(ge=0, le=CELL_COUNT)
    bombs: int = Field(ge=0, le=CELL_COUNT)
    bags: int = Field(ge=0, le=CELL_COUNT)
    diamonds: int = Field(ge=0, le=CELL_COUNT)
    payout_known: bool

    @field_validator("bet", "payout", "net", mode="before")
    @classmethod
    def _validate_money_type(cls, value: object) -> object:
        return _reject_float_money(value)

    @field_validator("mine_count")
    @classmethod
    def _validate_mine_count(cls, value: int | None) -> int | None:
        if value is not None and value not in MINE_COUNTS:
            raise ValueError("mine_count must be 8, 9, or None")
        return value

    @model_validator(mode="after")
    def _check_feature_consistency(self) -> Self:
        if self.bags + self.diamonds != self.opened_safe:
            raise ValueError(
                "bags + diamonds must equal opened_safe: every revealed safe cell carries "
                f"one reward ({self.bags} + {self.diamonds} != {self.opened_safe})"
            )

        if self.end_reason is GameEndReason.BOMB:
            if self.outcome is not GameOutcome.LOSS or self.perfect_clear:
                raise ValueError("end_reason bomb requires outcome loss and perfect_clear False")
        elif self.end_reason is GameEndReason.PERFECT_CLEAR:
            if self.outcome is not GameOutcome.WIN or not self.perfect_clear:
                raise ValueError(
                    "end_reason perfect_clear requires outcome win and perfect_clear True"
                )
            if self.mine_count is None:
                raise ValueError("end_reason perfect_clear requires a known mine_count")
            if self.opened_safe != CELL_COUNT - self.mine_count:
                raise ValueError(
                    "end_reason perfect_clear requires opened_safe == CELL_COUNT - mine_count"
                )
        elif self.end_reason is GameEndReason.CASH_OUT:
            if self.outcome is not GameOutcome.WIN or self.perfect_clear:
                raise ValueError("end_reason cash_out requires outcome win and perfect_clear False")
        elif self.end_reason is GameEndReason.UNKNOWN and (
            self.outcome is not GameOutcome.UNKNOWN or self.perfect_clear
        ):
            raise ValueError("end_reason unknown requires outcome unknown and perfect_clear False")
        return self

    @classmethod
    def from_game(cls, game: Game) -> Self:
        """Derive features from ``game`` without guessing unknown payout semantics."""
        cells = game.board.cells
        revealed = [cell for cell in cells if cell.state is CellState.REVEALED]
        post_loss = [cell for cell in cells if cell.state is CellState.POST_LOSS]
        bombs = [cell for cell in cells if cell.state is CellState.BOMB]

        opened_safe = len(revealed)
        post_loss_safe = len(post_loss)
        bomb_count = len(bombs)
        bags = sum(cell.reward is RewardType.MONEY_BAG for cell in revealed)
        diamonds = sum(cell.reward is RewardType.DIAMOND for cell in revealed)

        mine_count = game.mine_count

        if game.outcome is GameOutcome.LOSS:
            end_reason = GameEndReason.BOMB
            perfect_clear = False
        elif game.outcome is GameOutcome.WIN:
            perfect_clear = mine_count is not None and opened_safe == CELL_COUNT - mine_count
            end_reason = GameEndReason.PERFECT_CLEAR if perfect_clear else GameEndReason.CASH_OUT
        else:
            end_reason = GameEndReason.UNKNOWN
            perfect_clear = False

        payout = game.payout
        net = game.net

        return cls(
            game_id=game.id,
            player=game.player,
            bet=game.bet,
            payout=payout,
            net=net,
            outcome=game.outcome,
            end_reason=end_reason,
            perfect_clear=perfect_clear,
            mine_count=mine_count,
            opened_safe=opened_safe,
            post_loss_safe=post_loss_safe,
            bombs=bomb_count,
            bags=bags,
            diamonds=diamonds,
            payout_known=payout is not None and net is not None,
        )


_DATAFRAME_COLUMNS = (
    "game_id",
    "player",
    "bet",
    "payout",
    "net",
    "outcome",
    "end_reason",
    "perfect_clear",
    "mine_count",
    "opened_safe",
    "post_loss_safe",
    "bombs",
    "bags",
    "diamonds",
    "payout_known",
)


def all_safe_reward_counts(games: Iterable[Game]) -> tuple[int, int]:
    """Return ``(diamonds, cells)`` over the final board's visible safe cells.

    Every non-mine cell appears either as :attr:`~niko_sweeper.domain.enums.CellState.REVEALED`
    (player-opened) or :attr:`~niko_sweeper.domain.enums.CellState.POST_LOSS` (gray, auto-shown
    at round end). Counting both gives the unconditional reward distribution the simulator
    samples when it assigns a reward to each safe cell. Counting only revealed cells is biased
    by the player's opening choices.
    """
    diamonds = 0
    cells = 0
    for game in games:
        for cell in game.board.cells:
            if cell.state is CellState.REVEALED or cell.state is CellState.POST_LOSS:
                cells += 1
                if cell.reward is RewardType.DIAMOND:
                    diamonds += 1
    return diamonds, cells


def all_safe_diamond_probability(games: Iterable[Game]) -> float | None:
    """Return the final-board safe-cell diamond rate, or ``None`` when no safe cells exist."""
    diamonds, cells = all_safe_reward_counts(games)
    if cells == 0:
        return None
    return diamonds / cells


class FeatureDataset(BaseModel):
    """An immutable collection of game features with modelling helpers.

    The original features keep money as ``Decimal``. :meth:`to_dataframe` is the explicit
    boundary where money is converted to ``float`` for regression; it is never written back.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    games: tuple[GameFeatures, ...] = ()

    @field_validator("games", mode="before")
    @classmethod
    def _coerce_games(cls, value: object) -> object:
        if isinstance(value, list | tuple):
            return tuple(value)
        return value

    @classmethod
    def from_games(cls, games: Iterable[Game]) -> Self:
        """Build a dataset by deriving features from each game."""
        return cls(games=tuple(GameFeatures.from_game(game) for game in games))

    def with_known_payout(self) -> Self:
        """Return a dataset containing only games whose payout and net are resolved."""
        return self.model_copy(
            update={"games": tuple(game for game in self.games if game.payout_known)}
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Return a pandas frame for modelling.

        Money columns (``bet``, ``payout``, ``net``) are converted to ``float`` here because
        statistical routines operate on numeric arrays. The underlying :class:`GameFeatures`
        objects remain exact Decimals and are the source of truth for storage.
        """
        rows: list[dict[str, Any]] = [
            {
                "game_id": str(game.game_id),
                "player": game.player,
                "bet": float(game.bet),
                "payout": None if game.payout is None else float(game.payout),
                "net": None if game.net is None else float(game.net),
                "outcome": game.outcome.value,
                "end_reason": game.end_reason.value,
                "perfect_clear": game.perfect_clear,
                "mine_count": game.mine_count,
                "opened_safe": game.opened_safe,
                "post_loss_safe": game.post_loss_safe,
                "bombs": game.bombs,
                "bags": game.bags,
                "diamonds": game.diamonds,
                "payout_known": game.payout_known,
            }
            for game in self.games
        ]
        return pd.DataFrame(rows, columns=list(_DATAFRAME_COLUMNS))

    @property
    def end_reason_counts(self) -> dict[GameEndReason, int]:
        """Return the number of games per inferred end reason."""
        counts = dict.fromkeys(GameEndReason, 0)
        for game in self.games:
            counts[game.end_reason] += 1
        return counts

    def bet_bucket_counts(self, bins: Sequence[float]) -> dict[str, int]:
        """Count games per bet bucket defined by consecutive ``bins`` edges.

        ``bins`` are passed straight to :func:`pandas.cut`; labels use interval notation so
        the bucket boundaries are explicit rather than hidden in a helper.
        """
        bets = pd.Series([float(game.bet) for game in self.games], dtype="float64")
        binned = pd.cut(bets, bins=list(bins))
        counts = binned.value_counts(sort=False)
        return {str(label): int(count) for label, count in counts.items()}
