from pathlib import Path

import numpy as np
import pytest

from niko_sweeper.ingest.ocr import (
    HeaderInfo,
    IngestEndReason,
    WalletInfo,
    bet_reward_crop,
    header_crop,
    infer_end_reason,
    parse_bet_reward,
    parse_header,
    parse_player,
    parse_wallet,
    player_crop,
    wallet_crop,
)


def wallet(balance: int, net: int, confidence: float = 0.9) -> WalletInfo:
    return WalletInfo(
        balance=balance,
        net=net,
        bet=balance - net,
        raw_text=f"Wallet: {balance} ({net})",
        confidence=confidence,
    )


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Perfect Clear!", IngestEndReason.PERFECT_CLEAR),
        ("PERFECT clear 9 mines", IngestEndReason.PERFECT_CLEAR),
        ("BOOM!", IngestEndReason.BOMB),
        ("Timed out!Auto-cashed out.", IngestEndReason.CASH_OUT),
        ("Withdraw", IngestEndReason.CASH_OUT),
        ("stop", IngestEndReason.CASH_OUT),
        ("something else", IngestEndReason.UNKNOWN),
        ("", IngestEndReason.UNKNOWN),
    ],
)
def test_parse_header_classifies_keywords(text: str, reason: IngestEndReason) -> None:
    parsed = parse_header(text, confidence=0.8)

    assert parsed.reason is reason
    assert parsed.raw_text == text
    assert parsed.confidence == 0.8


@pytest.mark.parametrize(
    ("text", "balance", "net", "bet"),
    [
        ("Wallet0(-25,000)", 0, -25000, 25000),
        ("Wallet: 2,368 (-1,200)", 2368, -1200, 3568),
        ("Wallct: 2,368 (-1,20)", 2368, -120, 2488),
        ("Wallet: 53,718 (+28,718)", 53718, 28718, 25000),
        ("Wallet: 1 234 (-5 678)", 1234, -5678, 6912),
        ("Wallet: 1.234 (-5.678)", 1234, -5678, 6912),
        ("Wallet: 2,3O8 (-1,2OO)", 2308, -1200, 3508),
        ("Wallet: １２３４（－５６７８）", 1234, -5678, 6912),  # noqa: RUF001
    ],
)
def test_parse_wallet_reads_two_numbers(text: str, balance: int, net: int, bet: int) -> None:
    parsed = parse_wallet(text, confidence=0.7)

    assert parsed is not None
    assert parsed.balance == balance
    assert parsed.net == net
    assert parsed.bet == bet
    assert parsed.raw_text == text
    assert parsed.confidence == 0.7


@pytest.mark.parametrize(
    "text",
    [
        "25,000",
        "Balance: 25,000 (-1,000)",
        "Wallet: 25,000",
        "Wallet: 25,000 (-1,000) (+2,000)",
        "Wallet: 50 (-10)",
        "Wallet: 40,000 (+1,000)",
        "Wallet: OO (-1,000)",
    ],
)
def test_parse_wallet_rejects_unsupported_or_unrelated_numbers(text: str) -> None:
    assert parse_wallet(text) is None


@pytest.mark.parametrize(
    ("text", "bet", "reward"),
    [
        ("Bet: 100 | Current Reward: 47", 100, 47),
        ("Bet 25,000 Current Reward 12,345", 25000, 12345),
        ("bet: １００ current reward: ４７", 100, 47),  # noqa: RUF001
        ("Current Reward: 47 | Bet: 100", 100, 47),
        ("Bet: 100", 100, None),
        ("Current Reward: 47", None, 47),
        ("Bet: 99 | Current Reward: 47", None, 47),
        ("Bet: 100 | Current Reward: -2", 100, None),
        ("Bet: 30001 | Current Reward: 1", None, 1),
        ("Bet: 500 | Current Reward: 6OO", 500, 600),
        ("Bet: 1O0 | Current Reward: 47", 100, 47),
        ("Bet: 1,0O0 | Current Reward: 6OO", 1000, 600),
        ("Bet: 1 000 | Current Reward: 6 000", 1000, 6000),
    ],
)
def test_parse_bet_reward_reads_labeled_amounts(
    text: str,
    bet: int | None,
    reward: int | None,
) -> None:
    parsed = parse_bet_reward(text, confidence=0.8)

    assert parsed is not None
    assert (parsed.bet, parsed.reward) == (bet, reward)
    assert parsed.raw_text == text
    assert parsed.confidence == 0.8


@pytest.mark.parametrize("text", ["", "Sweeper won 100", "Bet and reward are hidden"])
def test_parse_bet_reward_rejects_text_without_both_amounts(text: str) -> None:
    parsed = parse_bet_reward(text)
    assert parsed is None or (parsed.bet is None and parsed.reward is None)


@pytest.mark.parametrize(
    "text",
    [
        "Bet: OO",
        "Current Reward: OO",
        "Bet: OO | Current Reward: OO",
    ],
)
def test_parse_bet_reward_rejects_a_bare_oo_amount(text: str) -> None:
    parsed = parse_bet_reward(text)
    assert parsed is None or (parsed.bet is None and parsed.reward is None)


def test_parse_bet_reward_rejects_a_bare_oo_reward_without_touching_the_bet() -> None:
    parsed = parse_bet_reward("Bet: 500 | Current Reward: OO")

    assert parsed is not None
    assert parsed.bet == 500
    assert parsed.reward is None


def test_bet_reward_crop_scales_with_the_ui() -> None:
    bounds = (42, 96, 306, 368)
    image = np.zeros((900, 500, 3), dtype=np.uint8)

    base = bet_reward_crop(image, bounds, 1.0)
    scaled = bet_reward_crop(image, bounds, 1.25)

    assert base is not None and scaled is not None
    assert base.shape[2] == scaled.shape[2] == 3
    assert scaled.shape[0] > base.shape[0]
    assert scaled.shape[1] > base.shape[1]


def test_infer_prefers_consistent_explicit_headers() -> None:
    header_bomb = HeaderInfo(IngestEndReason.BOMB, "BOOM!", 0.9)
    header_cash = HeaderInfo(IngestEndReason.CASH_OUT, "Timed out", 0.9)
    header_perfect = HeaderInfo(IngestEndReason.PERFECT_CLEAR, "Perfect", 0.9)

    assert infer_end_reason(header_bomb, wallet(0, -25000), 9) is IngestEndReason.BOMB
    assert infer_end_reason(header_cash, wallet(2368, -120), 5) is IngestEndReason.CASH_OUT
    assert infer_end_reason(header_perfect, wallet(53718, 28718), 0) is (
        IngestEndReason.PERFECT_CLEAR
    )


@pytest.mark.parametrize(
    ("wallet_info", "gray", "expected"),
    [
        (wallet(0, -25000), 9, IngestEndReason.BOMB),
        (wallet(0, -1), 0, IngestEndReason.BOMB),
        (wallet(2368, -120), 5, IngestEndReason.CASH_OUT),
        (wallet(53718, 28718), 0, IngestEndReason.PERFECT_CLEAR),
        (wallet(0, 0), 0, IngestEndReason.UNKNOWN),
    ],
)
def test_infer_falls_back_to_wallet(
    wallet_info: WalletInfo,
    gray: int,
    expected: IngestEndReason,
) -> None:
    assert infer_end_reason(None, wallet_info, gray) is expected
    unknown_header = HeaderInfo(IngestEndReason.UNKNOWN, "?", 0.5)
    assert infer_end_reason(unknown_header, wallet_info, gray) is expected


def test_infer_flags_and_overrides_contradictory_headers() -> None:
    warnings: list[str] = []
    header = HeaderInfo(IngestEndReason.PERFECT_CLEAR, "Perfect", 0.9)

    reason = infer_end_reason(header, wallet(2368, -120), 3, warnings)

    assert reason is IngestEndReason.CASH_OUT
    assert warnings and "contradicts" in warnings[0]

    cash_header = HeaderInfo(IngestEndReason.CASH_OUT, "cash", 0.9)
    assert infer_end_reason(cash_header, wallet(0, -100), 9) is IngestEndReason.BOMB
    assert infer_end_reason(HeaderInfo(IngestEndReason.BOMB, "boom", 0.9), None, 9) is (
        IngestEndReason.BOMB
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Saleh NIKO used 🎲 sweeper", "saleh"),
        ("-mae :3 (infrequent yapper) NIKO used sweeper", "-mae"),
        ("ralsei4delta used sweeper", "ralsei4delta"),
        ("EVIL AIRA ... used", "evil aira"),
        ("Dead MrBirbst used sweeper", "dead mrbirbst"),
        ("NIKO used 🎲 sweeper", None),
        ("used sweeper", None),
        ("(odd) Niko used sweeper", None),
        ("WNiko usedtsweeper", None),
        ("no bot evidence here", None),
    ],
)
def test_parse_player_requires_evidence(text: str, expected: str | None) -> None:
    assert parse_player(text) == expected


def test_crop_helpers_use_the_calibrated_regions() -> None:
    image = np.zeros((660, 315, 3), dtype=np.uint8)

    header = header_crop(image, 300)
    wallet_band = wallet_crop(image, 300)
    player = player_crop(image, 300)

    assert header is not None and header.shape == (52, 276, 3)
    assert wallet_band is not None and wallet_band.shape == (40, 276, 3)
    assert player is not None and player.shape == (65, 276, 3)
    assert player_crop(image, 50) is None
    assert wallet_crop(image, 400) is None


@pytest.mark.vision
@pytest.mark.parametrize(
    ("filename", "reason", "balance", "net"),
    [
        ("board_boom.png", IngestEndReason.BOMB, 0, -25000),
        ("board_perfect.png", IngestEndReason.PERFECT_CLEAR, 53718, 28718),
    ],
)
def test_reads_header_and_wallet_from_committed_fixtures(
    filename: str,
    reason: IngestEndReason,
    balance: int,
    net: int,
) -> None:
    from PIL import Image  # noqa: PLC0415

    from niko_sweeper.ingest.board import detect_boards  # noqa: PLC0415
    from niko_sweeper.ingest.ocr import ocr_board_header, ocr_board_wallet  # noqa: PLC0415

    fixture = Path(__file__).resolve().parents[2] / "fixtures" / "vision" / filename
    image = np.asarray(Image.open(fixture).convert("RGB"))
    boards = detect_boards(image)
    assert len(boards) == 1
    top = boards[0].top

    header_text = ocr_board_header(image, top)
    wallet_text = ocr_board_wallet(image, top)

    assert header_text is not None and header_text.text
    assert wallet_text is not None and wallet_text.text
    parsed_header = parse_header(header_text.text, header_text.confidence)
    parsed_wallet = parse_wallet(wallet_text.text, wallet_text.confidence)
    assert parsed_header.reason is reason
    assert parsed_wallet is not None
    assert (parsed_wallet.balance, parsed_wallet.net) == (balance, net)


def test_scaled_crop_helpers_use_the_new_board_geometry() -> None:
    image = np.zeros((900, 400, 3), dtype=np.uint8)

    header = header_crop(image, 300, 1.25)
    wallet_band = wallet_crop(image, 300, 1.25)
    player = player_crop(image, 300, 1.25)

    assert header is not None and header.shape == (65, 345, 3)
    assert wallet_band is not None and wallet_band.shape == (50, 345, 3)
    assert player is not None and player.shape == (81, 345, 3)


def test_production_wallet_can_keep_an_out_of_range_implied_bet() -> None:
    parsed = parse_wallet("Wallet: 162,398 (+10,571)", confidence=0.9, validate_bet=False)

    assert parsed is not None
    assert (parsed.balance, parsed.net) == (162398, 10571)
    assert parse_wallet("Wallet: 162,398 (+10,571)") is None
