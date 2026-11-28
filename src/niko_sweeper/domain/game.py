"""Game records, provenance, and payout observations."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

from niko_sweeper.domain.board import CELL_COUNT, Board
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind

MINE_COUNTS: frozenset[int] = frozenset({8, 9})
MIN_BET = Decimal("100")
MAX_BET = Decimal("30000")


def _reject_float_money(value: object) -> object:
    if isinstance(value, float):
        raise ValueError("money must be a Decimal or a decimal string, never a float")
    return value


def _decimal_to_string(value: Decimal) -> str:
    # Plain notation keeps storage and JSON free of scientific notation.
    return format(value, "f")


def _check_finite_non_negative(value: Decimal, label: str) -> Decimal:
    if not value.is_finite():
        raise ValueError(f"{label} must be finite")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


Money = Annotated[
    Decimal,
    BeforeValidator(_reject_float_money),
    PlainSerializer(_decimal_to_string, return_type=str, when_used="json"),
]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Provenance(BaseModel):
    """Traceability data tying a game back to its source frame or manual entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_path: str | None = None
    source_sha256: str | None = None
    frame_time_sec: float | None = Field(default=None, ge=0.0)
    crop_profile_id: int | None = None
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    reviewed_by_user: bool = False
    raw_text: str | None = None


class PayoutObservation(BaseModel):
    """Text captured from chat before bet and payout are fully parsed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_text: str
    bet: Money | None = None
    payout: Money | None = None
    currency: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("bet")
    @classmethod
    def _validate_bet(cls, value: Decimal | None) -> Decimal | None:
        return None if value is None else _check_finite_non_negative(value, "bet")

    @field_validator("payout")
    @classmethod
    def _validate_payout(cls, value: Decimal | None) -> Decimal | None:
        return None if value is None else _check_finite_non_negative(value, "payout")


class Game(BaseModel):
    """One completed or partially understood round.

    Models are immutable; editing a record means building a new instance and saving it via
    the repository.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    player: str | None = None
    bet: Money
    payout: Money | None = None
    payout_kind: PayoutKind = PayoutKind.UNKNOWN
    outcome: GameOutcome = GameOutcome.UNKNOWN
    mine_count: int | None = None
    board: Board
    provenance: Provenance = Field(default_factory=Provenance)
    payout_raw: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)

    @field_validator("created_at")
    @classmethod
    def _normalize_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware UTC")
        return value.astimezone(UTC)

    @field_validator("bet")
    @classmethod
    def _validate_bet(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("bet must be finite")
        if value < MIN_BET or value > MAX_BET:
            raise ValueError(f"bet must be between {MIN_BET} and {MAX_BET}")
        return value

    @field_validator("payout")
    @classmethod
    def _validate_payout(cls, value: Decimal | None) -> Decimal | None:
        return None if value is None else _check_finite_non_negative(value, "payout")

    @field_validator("mine_count")
    @classmethod
    def _validate_mine_count(cls, value: int | None) -> int | None:
        if value is not None and value not in MINE_COUNTS:
            raise ValueError("mine_count must be 8 or 9 when present")
        return value

    @model_validator(mode="after")
    def _derive_mine_count(self) -> Self:
        derived = self._derive_mine_count_from_board()
        derived_valid = derived if derived in MINE_COUNTS else None

        if self.mine_count is None:
            if derived_valid is not None:
                object.__setattr__(self, "mine_count", derived_valid)
        elif derived_valid is not None and self.mine_count != derived_valid:
            raise ValueError(
                f"mine_count {self.mine_count} contradicts board-derived {derived_valid}"
            )
        return self

    def _derive_mine_count_from_board(self) -> int | None:
        # A final board is fully revealed by the bot. An incomplete board (manual entry or a
        # failed read) cannot distinguish hidden safe cells from hidden mines, so it must not
        # be used to infer the total.
        if any(cell.state is CellState.HIDDEN for cell in self.board.cells):
            return None

        if self.outcome is GameOutcome.LOSS:
            bomb_count = sum(cell.state is CellState.BOMB for cell in self.board.cells)
            return bomb_count if bomb_count > 0 else None

        if self.outcome is GameOutcome.WIN:
            visible_safe = sum(
                cell.state in (CellState.REVEALED, CellState.POST_LOSS) for cell in self.board.cells
            )
            return CELL_COUNT - visible_safe

        return None

    @property
    def net(self) -> Decimal | None:
        """Return the profit contribution of this game, or ``None`` when unresolved."""
        if self.payout is None:
            return None
        if self.payout_kind is PayoutKind.GROSS:
            return self.payout - self.bet
        if self.payout_kind is PayoutKind.NET:
            return self.payout
        return None
