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
# The 2026-12-07 UI places the outcome header closer to the board; if the scaled default band
# yields no known outcome, this tight reference band is tried before rejecting the board.
HEADER_FALLBACK_ABOVE_TOP: int = 45
HEADER_FALLBACK_GAP: int = 2
PLAYER_ABOVE_TOP: int = 120
PLAYER_BOTTOM: int = 55
WALLET_HEIGHT: int = 40
BET_REWARD_GAP_BELOW: int = 2
BET_REWARD_BAND_HEIGHT: int = 130
BET_REWARD_X_PAD: int = 8

RGB_NDIM = 3
RGB_CHANNELS = 3

WALLET_Y_OFFSET: int = (BOARD_ROWS - 1) * CELL_PITCH_Y + CELL_HEIGHT


def _scale_px(value: int, scale: float) -> int:
    return round(value * scale + 1e-9)


_WALLET_TOKEN = re.compile(r"wall[ce]t\w*", re.IGNORECASE)
_BET_TOKEN = re.compile(r"\bbet\b", re.IGNORECASE)
_REWARD_TOKEN = re.compile(r"\b(?:current\s+)?reward\b", re.IGNORECASE)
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
# OCR frequently renders ``0`` as ``O``/``o`` inside numeric fields. Fix only a whole numeric
# token that already contains a real digit, bounded away from identifiers, so labels and words
# stay untouched and a bare ``OO`` never becomes ``0``.
_AMOUNT_TOKEN = re.compile(r"(?<![A-Za-z0-9])[0-9Oo]+(?:[.,][0-9Oo]+)*(?![A-Za-z0-9])")
_OCR_ZERO = str.maketrans({"O": "0", "o": "0"})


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


@dataclass(frozen=True, slots=True)
class BetRewardInfo:
    """Bet and current-reward amounts read from the unfinished-game text.

    Either field is ``None`` when its label or a plausible amount is missing. A missing value is
    never guessed; the overlay shows a dash instead.
    """

    bet: int | None
    reward: int | None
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


def parse_wallet(
    text: str,
    confidence: float = 0.0,
    *,
    validate_bet: bool = True,
) -> WalletInfo | None:
    """Parse a wallet line into balance, signed net, and an implied bet.

    A wallet-like token is required before any numbers, so unrelated numbers on the same
    line are ignored. Exactly two numbers must follow the token: balance after the round
    and the signed net. With ``validate_bet`` the implied test-environment bet
    ``balance - net`` must be in range; with production wallets the balance is cumulative,
    so callers that supply a bet separately set ``validate_bet=False`` and keep the raw
    amounts.

    Returns:
        The parsed wallet, or ``None`` when the line is missing, malformed, or (when
        validating) implies an out-of-range bet.
    """
    normalized = text.translate(_FULLWIDTH)
    token = _WALLET_TOKEN.search(normalized)
    if token is None:
        return None

    numbers = _NUMBER.findall(_normalize_amount_letters(normalized[token.start() :]))
    if len(numbers) != WALLET_NUMBER_COUNT:
        return None

    balance = _to_int(numbers[0])
    net = _to_int(numbers[1])
    bet = balance - net
    if validate_bet and not MIN_BET <= bet <= MAX_BET:
        return None
    return WalletInfo(
        balance=balance,
        net=net,
        bet=bet,
        raw_text=text,
        confidence=confidence,
    )


def parse_bet_reward(text: str, confidence: float = 0.0) -> BetRewardInfo | None:
    """Parse a ``Bet: … | Current Reward: …`` line from an unfinished game.

    The parser is label-driven: a number is only accepted from the text between its own label
    and the other label. The bet must fall inside the supported 100..30,000 range; the current
    reward must be non-negative. A missing or implausible amount stays ``None`` instead of being
    guessed, and ``None`` is returned when neither label is present.

    Args:
        text: Raw OCR text near the board.
        confidence: Mean OCR confidence for the crop, stored for provenance.

    Returns:
        The parsed amounts, or ``None`` when the text contains neither label.
    """
    normalized = text.translate(_FULLWIDTH)
    bet_match = _BET_TOKEN.search(normalized)
    reward_match = _REWARD_TOKEN.search(normalized)
    if bet_match is None and reward_match is None:
        return None

    bet = _labeled_amount(
        normalized,
        bet_match,
        reward_match,
        minimum=int(MIN_BET),
        maximum=int(MAX_BET),
    )
    reward = _labeled_amount(
        normalized,
        reward_match,
        bet_match,
        minimum=0,
        maximum=None,
    )
    if bet is None and reward is None:
        return None
    return BetRewardInfo(
        bet=bet,
        reward=reward,
        raw_text=text,
        confidence=confidence,
    )


def _labeled_amount(
    text: str,
    match: re.Match[str] | None,
    other: re.Match[str] | None,
    *,
    minimum: int,
    maximum: int | None,
) -> int | None:
    if match is None:
        return None
    start = match.end()
    end = other.start() if other is not None and other.start() > start else len(text)
    number = _NUMBER.search(_normalize_amount_letters(text[start:end]))
    if number is None:
        return None
    try:
        value = _to_int(number.group(0))
    except ValueError:
        return None
    if value < minimum:
        return None
    if maximum is not None and value > maximum:
        return None
    return value


def _normalize_amount_letters(text: str) -> str:
    """Turn OCR ``O``/``o`` glyphs into ``0`` inside a label-bounded numeric token.

    Only a token that already contains a real digit is rewritten, and the token must stand
    alone (not touch other letters or digits), so ``6OO`` becomes ``600`` while labels such as
    ``Reward`` and a bare ``OO`` are left unchanged and later rejected by the number parser.
    """

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if not any(character.isdigit() for character in token):
            return token
        return token.translate(_OCR_ZERO)

    return _AMOUNT_TOKEN.sub(_replace, text)


def infer_end_reason(
    header: HeaderInfo | None,
    wallet: WalletInfo | None,
    gray_cells: int,
    warnings: list[str] | None = None,
    *,
    production_wallet: bool = False,
) -> IngestEndReason:
    """Resolve the end reason, preferring a consistent explicit header.

    Args:
        header: Parsed header, or ``None`` when the crop produced no text.
        wallet: Parsed wallet, or ``None`` when the bet could not be recovered.
        gray_cells: Number of post-loss (gray) safe cells on the final board.
        warnings: Optional list that receives contradiction messages.
        production_wallet: When true, a bomb may leave a non-zero cumulative balance, so a
            negative net is sufficient evidence instead of the test-environment zero balance.

    Returns:
        The resolved reason. ``InferEndReason.UNKNOWN`` means the evidence is insufficient.
    """
    flagged = warnings if warnings is not None else []
    fallback = _infer_from_wallet(wallet, gray_cells)
    if header is None or header.reason is IngestEndReason.UNKNOWN:
        return fallback

    if _is_consistent(header.reason, wallet, gray_cells, production_wallet=production_wallet):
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


def header_crop(image: np.ndarray, top: int, scale: float = 1.0) -> np.ndarray | None:
    """Return the header band above a board, or ``None`` when it is out of frame."""
    return _band(
        image,
        top - _scale_px(HEADER_ABOVE_TOP, scale),
        top - _scale_px(HEADER_GAP, scale),
        scale=scale,
    )


def wallet_crop(image: np.ndarray, top: int, scale: float = 1.0) -> np.ndarray | None:
    """Return the wallet band below a board, or ``None`` when it is out of frame."""
    start = top + _scale_px(WALLET_Y_OFFSET, scale)
    return _band(image, start, start + _scale_px(WALLET_HEIGHT, scale), scale=scale)


def player_crop(image: np.ndarray, top: int, scale: float = 1.0) -> np.ndarray | None:
    """Return the player line band above a board, or ``None`` when only part is visible."""
    y0 = max(0, top - _scale_px(PLAYER_ABOVE_TOP, scale))
    y1 = min(image.shape[0], top - _scale_px(PLAYER_BOTTOM, scale))
    if y1 <= y0:
        return None
    return _crop_x(image, y0, y1, scale=scale)


def ocr_board_header(image: np.ndarray, top: int, scale: float = 1.0) -> OcrText | None:
    """Read the header above ``top``; ``None`` when the crop is empty.

    The scaled band is tried first. If it yields no recognized outcome, the tight reference
    band is used because newer UI versions place the header closer to the board.
    """
    crop = header_crop(image, top, scale)
    text = None if crop is None else read_text(crop)
    if text is not None and parse_header(text.text, text.confidence).reason is not (
        IngestEndReason.UNKNOWN
    ):
        return text
    fallback = _band(
        image,
        top - HEADER_FALLBACK_ABOVE_TOP,
        top - HEADER_FALLBACK_GAP,
        scale=scale,
    )
    fallback_text = None if fallback is None else read_text(fallback)
    if fallback_text is not None:
        parsed = parse_header(fallback_text.text, fallback_text.confidence)
        if parsed.reason is not IngestEndReason.UNKNOWN:
            return fallback_text
    return text


def ocr_board_wallet(image: np.ndarray, top: int, scale: float = 1.0) -> OcrText | None:
    """Read the wallet below ``top``; ``None`` when the crop is empty."""
    crop = wallet_crop(image, top, scale)
    return None if crop is None else read_text(crop)


def bet_reward_crop(
    image: np.ndarray,
    bounds: tuple[int, int, int, int],
    scale: float = 1.0,
) -> np.ndarray | None:
    """Return the band that holds the unfinished-game Bet/Reward text.

    The band starts just below the board grid and is kept within the board's horizontal span so
    it cannot read the overlay's own panel when the overlay sits beside the game.
    """
    left, _top, right, bottom = bounds
    height, width = image.shape[0], image.shape[1]
    y0 = min(height, max(0, bottom + _scale_px(BET_REWARD_GAP_BELOW, scale)))
    y1 = min(height, max(y0, bottom + _scale_px(BET_REWARD_BAND_HEIGHT, scale)))
    x0 = min(width, max(0, left - _scale_px(BET_REWARD_X_PAD, scale)))
    x1 = min(width, max(x0, right + _scale_px(BET_REWARD_X_PAD, scale)))
    if y1 <= y0 or x1 <= x0:
        return None
    return image[y0:y1, x0:x1]


def ocr_bet_reward(
    image: np.ndarray,
    bounds: tuple[int, int, int, int],
    scale: float = 1.0,
) -> BetRewardInfo | None:
    """Read and parse the Bet/Current-Reward text below a board."""
    crop = bet_reward_crop(image, bounds, scale)
    if crop is None:
        return None
    text = read_text(crop)
    if not text.text:
        return None
    return parse_bet_reward(text.text, text.confidence)


def ocr_player_line(image: np.ndarray, top: int, scale: float = 1.0) -> OcrText | None:
    """Read the player line above ``top``; ``None`` when no band is visible."""
    crop = player_crop(image, top, scale)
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
    *,
    production_wallet: bool = False,
) -> bool:
    if reason is IngestEndReason.BOMB:
        if wallet is None:
            return True
        if production_wallet:
            return wallet.net < 0
        return wallet.balance == 0 and wallet.net < 0
    if reason is IngestEndReason.CASH_OUT:
        return wallet is None or wallet.balance > 0 or production_wallet
    if reason is IngestEndReason.PERFECT_CLEAR:
        return gray_cells == 0 and (wallet is None or wallet.balance > 0 or production_wallet)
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


def _band(image: np.ndarray, y0: int, y1: int, *, scale: float = 1.0) -> np.ndarray | None:
    start = max(0, y0)
    end = min(image.shape[0], y1)
    if end <= start:
        return None
    return _crop_x(image, start, end, scale=scale)


def _crop_x(
    image: np.ndarray,
    y0: int,
    y1: int,
    *,
    scale: float = 1.0,
) -> np.ndarray | None:
    x0 = min(_scale_px(CROP_LEFT, scale), image.shape[1])
    x1 = min(_scale_px(CROP_RIGHT, scale), image.shape[1])
    if x1 <= x0:
        return None
    return image[y0:y1, x0:x1]
