"""Qt-free live session log: manual round entries and convergence statistics.

The live session is deliberately separate from the verified game database. It records what the
player actually did in the current session so the user can compare the observed mean net per game
against the H8-aware simulation target. Entries are append-only JSONL, and money is always
:class:`~decimal.Decimal`, never binary float.

The target is a **stale legacy reference**: it comes from the pre-2026-12-10 all-8 generator
fit, the all-8 payout model, and the H8-aware 200-particle policy at first click ``(3,3)`` on
2,000 paired synthetic boards. The live version now generates both 8- and 9-mine boards, so the
target must not be presented as current until the mixed-era first-click tournament is rerun. The
live session cannot prove future profitability; it only shows the current sample against that
historical benchmark.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Self
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

_log = structlog.get_logger(__name__)

LIVE_SESSION_FILENAME = "live_session.jsonl"
# STALE legacy target. H8-aware 200-particle benchmark on 2,000 finalist games per cell at first
# click (3,3), bet 30,000, 20 games/hour (data/reports/first_click_h8_2026-12-08/results.json).
# It predates the 2026-12-10 return to mixed 8/9-mine generation and is kept only for historical
# comparison. Do not treat it as the current target before rerunning the first-click tournament.
TARGET_MEAN_NET = Decimal("6375.3740156525633160")
NORMAL_95_Z = Decimal("1.96")
BET_MIN = Decimal("100")
BET_MAX = Decimal("30000")


class LiveSessionAction(StrEnum):
    """How the logged round ended."""

    CASH_OUT = "cash_out"
    PERFECT_CLEAR = "perfect_clear"
    BOMB = "bomb"
    OTHER = "other"


def _as_decimal(value: object) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise ValueError("money must be numeric, not a boolean")
    if isinstance(value, (int, str)):
        return Decimal(value)
    raise ValueError("money must be a Decimal, int, or decimal string")


class LiveSessionEntry(BaseModel):
    """One manually logged live round.

    ``net`` is always ``payout - bet``. It is derived when omitted and rejected when supplied
    inconsistently, so a durable log cannot silently disagree with its own bet and payout.
    """

    model_config = ConfigDict(extra="ignore")

    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    bet: Decimal = Field(ge=BET_MIN, le=BET_MAX)
    payout: Decimal = Field(ge=Decimal(0))
    net: Decimal
    action: LiveSessionAction = LiveSessionAction.CASH_OUT
    advice: str | None = None
    followed_advice: bool | None = None

    @field_validator("bet", "payout", "net", mode="before")
    @classmethod
    def _reject_float_money(cls, value: object) -> object:
        if isinstance(value, float):
            raise ValueError("money must be a Decimal or decimal string, not float")
        return value

    @field_validator("bet", "payout", "net")
    @classmethod
    def _require_finite_money(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("money must be finite")
        return value

    @field_validator("created_at")
    @classmethod
    def _normalize_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware UTC")
        return value.astimezone(UTC)

    @model_validator(mode="before")
    @classmethod
    def _derive_net(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "net" in data:
            return data
        bet = data.get("bet")
        payout = data.get("payout")
        if bet is None or payout is None:
            return data
        values = dict(data)
        values["net"] = _as_decimal(payout) - _as_decimal(bet)
        return values

    @model_validator(mode="after")
    def _check_net_matches_payout(self) -> Self:
        expected = self.payout - self.bet
        if self.net != expected:
            raise ValueError(f"net must equal payout - bet ({expected}), got {self.net}")
        return self


class LiveSessionStore:
    """Append-only JSONL store for live session entries.

    Appends use one line and one write; :func:`os.fsync` is enabled by default for durability.
    Reading skips malformed lines with a warning instead of failing the whole session. Clearing
    replaces the file atomically so a crash cannot leave a partially truncated log.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        """Return the JSONL file this store reads and writes."""
        return self._path

    def append(self, entry: LiveSessionEntry, *, fsync: bool = True) -> None:
        """Append ``entry`` as one JSON line.

        Args:
            entry: Validated live session entry.
            fsync: Flush the line to disk when true.

        Raises:
            OSError: If the directory cannot be created or the file cannot be written.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = entry.model_dump_json()
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())

    def load(self) -> list[LiveSessionEntry]:
        """Return every valid entry in file order, skipping corrupt lines with a warning."""
        if not self._path.exists():
            return []
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            _log.warning("live_session.read_failed", path=str(self._path), error=str(exc))
            return []

        entries: list[LiveSessionEntry] = []
        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                entries.append(LiveSessionEntry.model_validate_json(line))
            except (ValidationError, ValueError) as exc:
                _log.warning(
                    "live_session.invalid_line",
                    path=str(self._path),
                    line=line_number,
                    error=str(exc),
                )
        return entries

    def clear(self) -> None:
        """Atomically replace the log with an empty file, or do nothing if it is absent.

        Raises:
            OSError: If the empty replacement file cannot be written or swapped in.
        """
        if not self._path.exists():
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self._path.parent,
            prefix=f".{self._path.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.flush()
                os.fsync(handle.fileno())
            temporary_path.replace(self._path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Observed live session statistics compared with the H8-aware target.

    ``stderr`` is the sample standard error of net per game. ``ci_low``/``ci_high`` are the
    normal 95% interval (``mean ± 1.96 * stderr``); with fewer than two games the interval
    collapses to the mean because no sample variance exists. ``target_delta`` is
    ``mean_net - TARGET_MEAN_NET``, so a positive value means the session is above the target.
    For an empty session every money field is zero and ``target_delta`` is zero rather than the
    target's negation.
    """

    games: int
    mean_net: Decimal
    stderr: Decimal
    ci_low: Decimal
    ci_high: Decimal
    net_per_hour: Decimal
    target_delta: Decimal


def summarize(entries: list[LiveSessionEntry], *, games_per_hour: int) -> SessionSummary:
    """Summarize ``entries`` with sample standard error and a normal 95% confidence interval.

    Args:
        entries: Logged live session entries.
        games_per_hour: Expected play rate used to scale the mean net per hour.

    Returns:
        A :class:`SessionSummary` with Decimal money values.

    Raises:
        ValueError: If ``games_per_hour`` is below one.
    """
    if games_per_hour < 1:
        raise ValueError("games_per_hour must be at least 1")

    count = len(entries)
    if count == 0:
        zero = Decimal(0)
        return SessionSummary(
            games=0,
            mean_net=zero,
            stderr=zero,
            ci_low=zero,
            ci_high=zero,
            net_per_hour=zero,
            target_delta=zero,
        )

    nets = [entry.net for entry in entries]
    mean = sum(nets, Decimal(0)) / Decimal(count)
    if count == 1:
        stderr = Decimal(0)
    else:
        variance = sum(((net - mean) ** 2 for net in nets), Decimal(0)) / Decimal(count - 1)
        stderr = (variance / Decimal(count)).sqrt()

    half_width = NORMAL_95_Z * stderr
    return SessionSummary(
        games=count,
        mean_net=mean,
        stderr=stderr,
        ci_low=mean - half_width,
        ci_high=mean + half_width,
        net_per_hour=mean * Decimal(games_per_hour),
        target_delta=mean - TARGET_MEAN_NET,
    )


__all__ = [
    "BET_MAX",
    "BET_MIN",
    "LIVE_SESSION_FILENAME",
    "NORMAL_95_Z",
    "TARGET_MEAN_NET",
    "LiveSessionAction",
    "LiveSessionEntry",
    "LiveSessionStore",
    "SessionSummary",
    "summarize",
]
