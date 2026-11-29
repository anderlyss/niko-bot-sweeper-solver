"""Text recognition and parsing for the chat blocks around a board.

RapidOCR is imported lazily so importing this module (and the pure parsers below) stays
light. Every parser is conservative: text that does not carry enough evidence returns
``None`` instead of a guessed player, wallet, or outcome.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Any

import numpy as np

from niko_sweeper.domain.board import BOARD_ROWS
from niko_sweeper.domain.game import MAX_BET, MIN_BET
from niko_sweeper.ingest.board import CELL_HEIGHT, CELL_PITCH_Y

OCR_SCALE: int = 4
OCR_RESULT_PARTS: int = 3
WALLET_NUMBER_COUNT: int = 2
MIN_PLAYER_ALPHA: int = 2
CROP_LEFT: int = 14
CROP_RIGHT: int = 290
HEADER_ABOVE_TOP: int = 55
HEADER_GAP: int = 3
PLAYER_ABOVE_TOP: int = 120
PLAYER_BOTTOM: int = 55
WALLET_HEIGHT: int = 40

RGB_NDIM = 3
RGB_CHANNELS = 3

WALLET_Y_OFFSET: int = (BOARD_ROWS - 1) * CELL_PITCH_Y + CELL_HEIGHT

_WALLET_TOKEN = re.compile(r"wall[ce]t\w*", re.IGNORECASE)
_NUMBER = re.compile(
    r"[-+]?\s*(?:\d{1,3}(?:[., ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)",
)
_NIKO = re.compile(r"niko", re.IGNORECASE)
_USED = re.compile(r"used", re.IGNORECASE)
_PARENTHETICAL = re.compile(r"\([^)]*\)")
_BRACKETED = re.compile(r"\[[^\]]*\]")
_FULLWIDTH = str.maketrans(
    {
        **{chr(0xFF10 + digit): str(digit) for digit in range(10)},
        chr(0xFF0C): ",",
        chr(0xFF0E): ".",
        chr(0xFF0B): "+",
        chr(0xFF0D): "-",
        "\u2212": "-",
        "\u3000": " ",
    }
)


class IngestEndReason(StrEnum):
    """Why a round ended, as read from chat or inferred from the wallet."""

    BOMB = "bomb"
    CASH_OUT = "cash_out"
    PERFECT_CLEAR = "perfect_clear"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class OcrText:
    """Recognized text and its mean per-line confidence."""

    text: str
    confidence: float


@dataclass(frozen=True, slots=True)
class HeaderInfo:
    """Outcome keyword parsed from the round-summary header."""

    reason: IngestEndReason
    raw_text: str
    confidence: float

    @property
    def end_reason(self) -> IngestEndReason:
        """Alias for :attr:`reason`, named after the pipeline concept."""
        return self.reason

    @property
    def text(self) -> str:
        """Alias for :attr:`raw_text`."""
        return self.raw_text


@dataclass(frozen=True, slots=True)
class WalletInfo:
    """Wallet line split into balance, signed net, and the implied bet."""

    balance: int
    net: int
    bet: int
    raw_text: str
    confidence: float


@lru_cache(maxsize=1)
def _engine() -> Any:
    from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

    return RapidOCR()


def read_text(image_rgb: np.ndarray, scale: int = OCR_SCALE) -> OcrText:
    """Upscale a text crop and read it with RapidOCR.

    Args:
        image_rgb: RGB crop with shape ``(height, width, 3)``.
        scale: Integer upscale factor; small Discord text needs at least 4.

    Returns:
        The joined line text and the mean line score. An empty result has confidence 0.

    Raises:
        ValueError: If the image is not RGB or ``scale`` is not positive.
    """
    if image_rgb.ndim != RGB_NDIM or image_rgb.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected an RGB crop, got shape {image_rgb.shape}")
    if scale <= 0:
        raise ValueError("scale must be positive")
    if image_rgb.size == 0:
        return OcrText("", 0.0)

    import cv2  # noqa: PLC0415

    big = cv2.resize(image_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    result, _ = _engine()(big)
    if not result:
        return OcrText("", 0.0)

    texts: list[str] = []
    scores: list[float] = []
    for item in result:
        if len(item) < OCR_RESULT_PARTS:
            continue
        text = str(item[1]).strip()
        if not text:
            continue
        texts.append(text)
        scores.append(float(item[2]))
    if not texts:
        return OcrText("", 0.0)
    return OcrText(" ".join(texts), min(1.0, max(0.0, sum(scores) / len(scores))))


def parse_header(text: str, confidence: float = 0.0) -> HeaderInfo:
    """Classify the summary header into an end reason.

    Keyword matching is case-insensitive. The checks are ordered so ``Perfect Clear`` is
    not mistaken for a cash-out because it also contains ``clear``.
    """
    lowered = text.casefold()
    if "perfect" in lowered:
        reason = IngestEndReason.PERFECT_CLEAR
    elif "boom" in lowered:
        reason = IngestEndReason.BOMB
    elif any(word in lowered for word in ("cash", "withdraw", "stop", "timed out")):
        reason = IngestEndReason.CASH_OUT
    else:
        reason = IngestEndReason.UNKNOWN
    return HeaderInfo(reason=reason, raw_text=text, confidence=confidence)


def parse_wallet(text: str, confidence: float = 0.0) -> WalletInfo | None:
    """Parse a wallet line into balance, signed net, and bet.

    A wallet-like token is required before any numbers, so unrelated numbers on the same
    line are ignored. Exactly two numbers must follow the token: balance after the round
    and the signed net. The bet is derived as ``balance - net`` and validated against the
    game rules.

    Returns:
        The parsed wallet, or ``None`` when the line is missing, malformed, or implies an
        out-of-range bet.
    """
    normalized = text.translate(_FULLWIDTH)
    token = _WALLET_TOKEN.search(normalized)
    if token is None:
        return None

    numbers = _NUMBER.findall(normalized[token.start() :])
    if len(numbers) != WALLET_NUMBER_COUNT:
        return None

    balance = _to_int(numbers[0])
    net = _to_int(numbers[1])
    bet = balance - net
    if not MIN_BET <= bet <= MAX_BET:
        return None
    return WalletInfo(
        balance=balance,
        net=net,
        bet=bet,
        raw_text=text,
        confidence=confidence,
    )


def infer_end_reason(
    header: HeaderInfo | None,
    wallet: WalletInfo | None,
    gray_cells: int,
    warnings: list[str] | None = None,
) -> IngestEndReason:
    """Resolve the end reason, preferring a consistent explicit header.

    Args:
        header: Parsed header, or ``None`` when the crop produced no text.
        wallet: Parsed wallet, or ``None`` when the bet could not be recovered.
        gray_cells: Number of post-loss (gray) safe cells on the final board.
        warnings: Optional list that receives contradiction messages.

    Returns:
        The resolved reason. ``InferEndReason.UNKNOWN`` means the evidence is insufficient.
    """
    flagged = warnings if warnings is not None else []
    fallback = _infer_from_wallet(wallet, gray_cells)
    if header is None or header.reason is IngestEndReason.UNKNOWN:
        return fallback

    if _is_consistent(header.reason, wallet, gray_cells):
        return header.reason

    flagged.append(
        f"header {header.reason.value!r} contradicts wallet/gray evidence; using {fallback.value!r}"
    )
    return fallback


def parse_player(text: str) -> str | None:
    """Extract a player name from the chat line above a board.

    The name is the part before the bot marker ``NIKO`` or the verb ``used``. Parenthetical
    badges, emoticons, timestamps, and other non-letter tokens are discarded. Output is
    whitespace-collapsed and case-folded; no evidence returns ``None``.
    """
    cut = _first_evidence(text)
    if cut is None:
        return None
    prefix = text[:cut]
    prefix = _PARENTHETICAL.sub(" ", prefix)
    prefix = _BRACKETED.sub(" ", prefix)

    cleaned: list[str] = []
    for token in prefix.split():
        kept = "".join(char for char in token if char.isalnum() or char in "_-'.")
        kept = kept.strip("._'")
        if any(char.isalpha() for char in kept):
            cleaned.append(kept)
    if not any(sum(char.isalpha() for char in token) >= MIN_PLAYER_ALPHA for token in cleaned):
        return None
    return " ".join(cleaned).casefold()


def header_crop(image: np.ndarray, top: int) -> np.ndarray | None:
    """Return the header band above a board, or ``None`` when it is out of frame."""
    return _band(image, top - HEADER_ABOVE_TOP, top - HEADER_GAP)


def wallet_crop(image: np.ndarray, top: int) -> np.ndarray | None:
    """Return the wallet band below a board, or ``None`` when it is out of frame."""
    start = top + WALLET_Y_OFFSET
    return _band(image, start, start + WALLET_HEIGHT)


def player_crop(image: np.ndarray, top: int) -> np.ndarray | None:
    """Return the player line band above a board, or ``None`` when only part is visible."""
    y0 = max(0, top - PLAYER_ABOVE_TOP)
    y1 = min(image.shape[0], top - PLAYER_BOTTOM)
    if y1 <= y0:
        return None
    return _crop_x(image, y0, y1)


def ocr_board_header(image: np.ndarray, top: int) -> OcrText | None:
    """Read the header above ``top``; ``None`` when the crop is empty."""
    crop = header_crop(image, top)
    return None if crop is None else read_text(crop)


def ocr_board_wallet(image: np.ndarray, top: int) -> OcrText | None:
    """Read the wallet below ``top``; ``None`` when the crop is empty."""
    crop = wallet_crop(image, top)
    return None if crop is None else read_text(crop)


def ocr_player_line(image: np.ndarray, top: int) -> OcrText | None:
    """Read the player line above ``top``; ``None`` when no band is visible."""
    crop = player_crop(image, top)
    return None if crop is None else read_text(crop)


def _infer_from_wallet(wallet: WalletInfo | None, gray_cells: int) -> IngestEndReason:
    if wallet is None:
        return IngestEndReason.UNKNOWN
    if wallet.balance == 0 and wallet.net < 0:
        return IngestEndReason.BOMB
    if wallet.balance > 0 and gray_cells == 0:
        return IngestEndReason.PERFECT_CLEAR
    if wallet.balance > 0:
        return IngestEndReason.CASH_OUT
    return IngestEndReason.UNKNOWN


def _is_consistent(
    reason: IngestEndReason,
    wallet: WalletInfo | None,
    gray_cells: int,
) -> bool:
    if reason is IngestEndReason.BOMB:
        return wallet is None or (wallet.balance == 0 and wallet.net < 0)
    if reason is IngestEndReason.CASH_OUT:
        return wallet is None or wallet.balance > 0
    if reason is IngestEndReason.PERFECT_CLEAR:
        return gray_cells == 0 and (wallet is None or wallet.balance > 0)
    return False


def _to_int(raw: str) -> int:
    normalized = raw.translate(_FULLWIDTH).strip()
    sign = -1 if normalized.startswith("-") else 1
    digits = re.sub(r"\D", "", normalized)
    if not digits:
        raise ValueError(f"number without digits: {raw!r}")
    return sign * int(digits)


def _first_evidence(text: str) -> int | None:
    positions = [match.start() for regex in (_NIKO, _USED) if (match := regex.search(text))]
    return min(positions) if positions else None


def _band(image: np.ndarray, y0: int, y1: int) -> np.ndarray | None:
    start = max(0, y0)
    end = min(image.shape[0], y1)
    if end <= start:
        return None
    return _crop_x(image, start, end)


def _crop_x(image: np.ndarray, y0: int, y1: int) -> np.ndarray | None:
    x0 = min(CROP_LEFT, image.shape[1])
    x1 = min(CROP_RIGHT, image.shape[1])
    if x1 <= x0:
        return None
    return image[y0:y1, x0:x1]
