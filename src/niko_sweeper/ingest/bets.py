"""Load user-supplied per-round bets for production recordings.

Production recordings show a cumulative wallet balance, so ``balance_after - net`` is the
balance before the round, not the bet. When the bets are known from outside the video, this
module loads them from a local sidecar in appearance order and validates their range.

The sidecar format is intentionally simple: one integer per non-bomb round, in video
appearance order. Blank lines and ``#`` comments are ignored. The file is user data and
should stay in the git-ignored ``data/`` directory.
"""

from __future__ import annotations

from pathlib import Path

from niko_sweeper.domain.game import MAX_BET, MIN_BET


def parse_bet_map(text: str) -> tuple[int, ...]:
    """Parse a bet sidecar into validated integers, preserving order.

    Args:
        text: Raw sidecar contents, one bet per line.

    Returns:
        The bets in file order.

    Raises:
        ValueError: If a line is not an integer or a bet is outside ``100..30000``.
    """
    bets: list[int] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.split("#", 1)[0].strip()
        if not stripped:
            continue
        try:
            value = int(stripped)
        except ValueError as exc:
            raise ValueError(f"bet sidecar line {line_number}: {raw!r} is not an integer") from exc
        if not MIN_BET <= value <= MAX_BET:
            raise ValueError(
                f"bet sidecar line {line_number}: {value} is outside {MIN_BET}..{MAX_BET}"
            )
        bets.append(value)
    return tuple(bets)


def read_bet_map(path: str | Path) -> tuple[int, ...]:
    """Read and validate a bet sidecar file.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the sidecar is malformed or contains an out-of-range bet.
    """
    return parse_bet_map(Path(path).read_text(encoding="utf-8"))
