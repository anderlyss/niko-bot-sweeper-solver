import re
from dataclasses import fields

import pytest
from PySide6.QtWidgets import QApplication

from niko_sweeper.ui.theme import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    Theme,
    ThemeManager,
    stylesheet,
    tokens,
)

pytestmark = pytest.mark.ui

HEX_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")


@pytest.mark.parametrize("theme", list(Theme))
def test_tokens_are_non_empty_hex_and_not_pure_black_or_white(theme: Theme) -> None:
    palette = tokens(theme)
    values = [getattr(palette, field.name) for field in fields(palette)]

    assert values
    for value in values:
        assert HEX_COLOUR.fullmatch(value)
        assert value.lower() not in {"#000000", "#ffffff"}


@pytest.mark.parametrize("theme", list(Theme))
def test_stylesheet_is_non_empty_and_contains_palette(theme: Theme) -> None:
    sheet = stylesheet(theme)

    assert sheet.strip()
    assert tokens(theme).background in sheet
    assert "QMainWindow" in sheet


def test_dark_and_light_stylesheets_are_distinct() -> None:
    assert DARK_TOKENS.background != LIGHT_TOKENS.background
    assert stylesheet(Theme.DARK) != stylesheet(Theme.LIGHT)


def test_theme_manager_applies_and_switches_theme(qapp: QApplication) -> None:
    manager = ThemeManager()
    assert manager.theme is Theme.DARK

    assert manager.apply(qapp) is Theme.DARK
    assert manager.apply(qapp, Theme.LIGHT) is Theme.LIGHT
    assert qapp.styleSheet() == stylesheet(Theme.LIGHT)
