from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from niko_sweeper.ui.live_session import (
    TARGET_MEAN_NET,
    LiveSessionAction,
    LiveSessionEntry,
    LiveSessionStore,
    summarize,
)


def _entry(  # noqa: PLR0913 - explicit test fixture values
    *,
    net: Decimal | None = None,
    bet: Decimal = Decimal("25000"),
    payout: Decimal | None = None,
    action: LiveSessionAction = LiveSessionAction.CASH_OUT,
    advice: str | None = None,
    followed: bool | None = None,
) -> LiveSessionEntry:
    if payout is None:
        if net is None:
            raise ValueError("provide net or payout")
        payout = bet + net
    return LiveSessionEntry(
        bet=bet,
        payout=payout,
        action=action,
        advice=advice,
        followed_advice=followed,
    )


def test_target_is_the_h8_aware_mixed_benchmark() -> None:
    assert Decimal("4856.272585896841157587036125") == TARGET_MEAN_NET


def test_entry_derives_net_from_decimal_bet_and_payout() -> None:
    entry = LiveSessionEntry(bet="25000", payout="12000")

    assert isinstance(entry.bet, Decimal)
    assert isinstance(entry.payout, Decimal)
    assert isinstance(entry.net, Decimal)
    assert entry.bet == Decimal("25000")
    assert entry.payout == Decimal("12000")
    assert entry.net == Decimal("-13000")


def test_entry_accepts_only_timezone_aware_created_at_and_normalizes_to_utc() -> None:
    source = datetime(2024, 1, 1, 15, 30, tzinfo=timezone(timedelta(hours=3)))

    entry = LiveSessionEntry(bet=100, payout=200, created_at=source)

    assert entry.created_at == datetime(2024, 1, 1, 12, 30, tzinfo=UTC)
    with pytest.raises(ValidationError):
        LiveSessionEntry(bet=100, payout=200, created_at=datetime(2024, 1, 1, 12, 30))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bet", Decimal("99")),
        ("bet", Decimal("30001")),
        ("payout", Decimal("-1")),
        ("bet", 25000.0),
        ("net", Decimal("-1")),
    ],
)
def test_entry_rejects_invalid_money(field: str, value: object) -> None:
    values: dict[str, object] = {"bet": Decimal("25000"), "payout": Decimal("12000")}
    values[field] = value

    with pytest.raises(ValidationError):
        LiveSessionEntry(**values)


def test_store_append_and_load_roundtrip(tmp_path: Path) -> None:
    store = LiveSessionStore(tmp_path / "data" / "live_session.jsonl")
    first = _entry(net=Decimal("-8000"))
    second = _entry(
        net=Decimal("2000"),
        action=LiveSessionAction.PERFECT_CLEAR,
        advice="Click (0,3)",
        followed=True,
    )

    store.append(first)
    store.append(second, fsync=False)

    loaded = store.load()
    assert loaded == [first, second]
    assert loaded[0].net == Decimal("-8000")
    assert loaded[1].followed_advice is True
    assert len(store.path.read_text(encoding="utf-8").splitlines()) == 2


def test_store_skips_corrupt_and_invalid_lines(tmp_path: Path) -> None:
    path = tmp_path / "live_session.jsonl"
    valid = _entry(net=Decimal("-5000"))
    invalid_payload = json.loads(_entry(net=Decimal("-1000")).model_dump_json())
    invalid_payload["bet"] = "99"
    path.write_text(
        "\n".join(
            [
                valid.model_dump_json(),
                "{not valid json",
                json.dumps(invalid_payload),
                "",
                _entry(net=Decimal("-2000")).model_dump_json(),
            ]
        ),
        encoding="utf-8",
    )

    loaded = LiveSessionStore(path).load()

    assert [entry.net for entry in loaded] == [Decimal("-5000"), Decimal("-2000")]


def test_store_load_missing_file_returns_empty(tmp_path: Path) -> None:
    store = LiveSessionStore(tmp_path / "missing.jsonl")

    assert store.load() == []
    store.clear()
    assert not store.path.exists()


def test_store_load_survives_an_undecodable_file(tmp_path: Path) -> None:
    path = tmp_path / "live_session.jsonl"
    path.write_bytes(b"\xff\xfe\x00")

    assert LiveSessionStore(path).load() == []


def test_store_clear_replaces_the_log(tmp_path: Path) -> None:
    store = LiveSessionStore(tmp_path / "live_session.jsonl")
    store.append(_entry(net=Decimal("-1000")))
    store.append(_entry(net=Decimal("-2000")))

    store.clear()

    assert store.path.exists()
    assert store.path.read_text(encoding="utf-8") == ""
    assert store.load() == []


def test_summary_empty_session_is_zeroed() -> None:
    summary = summarize([], games_per_hour=20)

    assert summary.games == 0
    assert summary.mean_net == Decimal(0)
    assert summary.stderr == Decimal(0)
    assert summary.ci_low == summary.mean_net == summary.ci_high
    assert summary.net_per_hour == Decimal(0)
    assert summary.target_delta == Decimal(0)


def test_summary_single_game_collapses_interval_to_mean() -> None:
    entry = _entry(net=TARGET_MEAN_NET)
    summary = summarize([entry], games_per_hour=20)

    assert summary.games == 1
    assert summary.mean_net == entry.net
    assert summary.stderr == Decimal(0)
    assert summary.ci_low == entry.net
    assert summary.ci_high == entry.net
    assert summary.net_per_hour == entry.net * 20
    assert summary.target_delta == entry.net - TARGET_MEAN_NET


def test_summary_uses_sample_stderr_and_normal_95_interval() -> None:
    summary = summarize(
        [_entry(net=Decimal("-9000")), _entry(net=Decimal("-7000"))],
        games_per_hour=20,
    )

    assert summary.games == 2
    assert summary.mean_net == Decimal("-8000")
    assert summary.stderr == Decimal("1000")
    assert summary.ci_low == Decimal("-9960")
    assert summary.ci_high == Decimal("-6040")
    assert summary.net_per_hour == Decimal("-160000")
    assert summary.target_delta == Decimal("-8000") - TARGET_MEAN_NET
    assert all(
        isinstance(value, Decimal)
        for value in (
            summary.mean_net,
            summary.stderr,
            summary.ci_low,
            summary.ci_high,
            summary.net_per_hour,
            summary.target_delta,
        )
    )


def test_summary_delta_is_mean_minus_target() -> None:
    summary = summarize([_entry(net=Decimal("-7000"))], games_per_hour=20)

    assert summary.target_delta == Decimal("-7000") - TARGET_MEAN_NET
    assert summary.target_delta == summary.mean_net - TARGET_MEAN_NET


def test_summary_scales_net_per_hour_from_preferences() -> None:
    summary = summarize([_entry(net=Decimal("-8000"))], games_per_hour=35)

    assert summary.net_per_hour == Decimal("-280000")


def test_summary_rejects_non_positive_games_per_hour() -> None:
    with pytest.raises(ValueError):
        summarize([_entry(net=Decimal("-8000"))], games_per_hour=0)
