from pathlib import Path

import pytest

from niko_sweeper.ingest.bets import parse_bet_map, read_bet_map


def test_parse_bet_map_preserves_order_and_ignores_comments() -> None:
    text = "# appearance order\n300\n\n100  # duplicate is kept\n30000\n"

    assert parse_bet_map(text) == (300, 100, 30000)


@pytest.mark.parametrize(
    "text",
    [
        "100\nnot-a-number\n",
        "99\n",
        "30001\n",
    ],
)
def test_parse_bet_map_rejects_malformed_or_out_of_range_values(text: str) -> None:
    with pytest.raises(ValueError, match="bet sidecar line"):
        parse_bet_map(text)


def test_read_bet_map_reads_a_local_sidecar(tmp_path: Path) -> None:
    sidecar = tmp_path / "bets.txt"
    sidecar.write_text("100\n5000\n", encoding="utf-8")

    assert read_bet_map(sidecar) == (100, 5000)
