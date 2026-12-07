"""Theme tokens and Qt Style Sheets for the desktop application."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from PySide6.QtWidgets import QApplication


class Theme(StrEnum):
    """Available colour schemes."""

    DARK = "dark"
    LIGHT = "light"


@dataclass(frozen=True, slots=True)
class ThemeTokens:
    """One complete palette. All values are six-digit hex colours.

    The palette follows the 60-30-10 rule: ``background`` and ``surface`` carry most of the
    area, ``text`` and borders keep hierarchy, and ``accent``/``primary`` mark actions and
    selection. No token is pure black or pure white; dark mode keeps contrast slightly lower.
    """

    background: str
    surface: str
    surface_alt: str
    border: str
    text: str
    text_muted: str
    accent: str
    accent_hover: str
    primary: str
    primary_hover: str
    on_primary: str
    selection: str
    success: str
    warning: str
    error: str
    disabled: str


DARK_TOKENS = ThemeTokens(
    background="#12151b",
    surface="#191d26",
    surface_alt="#212733",
    border="#2f3747",
    text="#e7eaf0",
    text_muted="#9aa3b5",
    accent="#79a9f7",
    accent_hover="#95bbfa",
    primary="#3f7fe8",
    primary_hover="#5a93ee",
    on_primary="#f3f6fc",
    selection="#2b3b55",
    success="#53c18c",
    warning="#e0a458",
    error="#e27a82",
    disabled="#5d6678",
)

LIGHT_TOKENS = ThemeTokens(
    background="#f3f5f9",
    surface="#fbfbfd",
    surface_alt="#edf0f6",
    border="#d3d9e5",
    text="#202633",
    text_muted="#5e6779",
    accent="#2f6fe4",
    accent_hover="#255dc4",
    primary="#2f6fe4",
    primary_hover="#255dc4",
    on_primary="#f8faff",
    selection="#dbe6fb",
    success="#1f9d63",
    warning="#a86a12",
    error="#c23b3b",
    disabled="#a9b1c0",
)


def tokens(theme: Theme) -> ThemeTokens:
    """Return the token set for ``theme``."""
    return DARK_TOKENS if theme is Theme.DARK else LIGHT_TOKENS


def stylesheet(theme: Theme) -> str:
    """Build the QSS for ``theme``.

    The sheet is intentionally plain: component styling lives here, and widgets opt into
    variants with object names (``PrimaryButton``, ``Card``) or the ``tone`` property.
    """
    t = tokens(theme)
    return f"""
QWidget {{
    background-color: {t.background};
    color: {t.text};
    font-family: "Segoe UI", "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 13px;
}}
QMainWindow, QDialog {{
    background-color: {t.background};
}}
QToolTip {{
    background-color: {t.surface_alt};
    color: {t.text};
    border: 1px solid {t.border};
    padding: 4px 6px;
}}
QFrame#Sidebar {{
    background-color: {t.surface};
    border-right: 1px solid {t.border};
}}
QLabel {{
    background-color: transparent;
}}
QLabel#Title {{
    font-size: 22px;
    font-weight: 600;
    color: {t.text};
}}
QLabel#SectionTitle {{
    font-size: 15px;
    font-weight: 600;
    color: {t.text};
}}
QLabel[tone="muted"] {{
    color: {t.text_muted};
}}
QLabel[tone="success"] {{
    color: {t.success};
}}
QLabel[tone="warning"] {{
    color: {t.warning};
}}
QLabel[tone="error"] {{
    color: {t.error};
}}
QFrame#Card {{
    background-color: {t.surface};
    border: 1px solid {t.border};
    border-radius: 12px;
}}
QWidget#LiveOverlay {{
    background-color: {t.surface};
    border: 1px solid {t.border};
    border-radius: 12px;
}}
QGroupBox {{
    background-color: {t.surface};
    border: 1px solid {t.border};
    border-radius: 10px;
    margin-top: 14px;
    padding: 14px 12px 12px 12px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 4px;
    color: {t.text_muted};
}}
QPushButton {{
    background-color: {t.surface_alt};
    color: {t.text};
    border: 1px solid {t.border};
    border-radius: 7px;
    padding: 7px 14px;
}}
QPushButton:hover {{
    background-color: {t.selection};
    border-color: {t.accent};
}}
QPushButton:pressed {{
    background-color: {t.border};
}}
QPushButton:disabled {{
    color: {t.disabled};
    background-color: {t.surface};
    border-color: {t.border};
}}
QPushButton#PrimaryButton {{
    background-color: {t.primary};
    color: {t.on_primary};
    border: 1px solid {t.primary};
    font-weight: 600;
}}
QPushButton#PrimaryButton:hover {{
    background-color: {t.primary_hover};
    border-color: {t.primary_hover};
}}
QPushButton#PrimaryButton:disabled {{
    background-color: {t.surface_alt};
    color: {t.disabled};
    border-color: {t.border};
}}
QFrame#Sidebar QPushButton {{
    background-color: transparent;
    border: none;
    border-radius: 8px;
    padding: 10px 14px;
    color: {t.text_muted};
    text-align: left;
    font-weight: 500;
}}
QFrame#Sidebar QPushButton:hover {{
    background-color: {t.surface_alt};
    color: {t.text};
}}
QFrame#Sidebar QPushButton:checked {{
    background-color: {t.selection};
    color: {t.text};
    font-weight: 600;
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background-color: {t.surface_alt};
    color: {t.text};
    border: 1px solid {t.border};
    border-radius: 6px;
    padding: 6px 8px;
    selection-background-color: {t.selection};
    selection-color: {t.text};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus, QTextEdit:focus {{
    border: 1px solid {t.accent};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QComboBox:disabled, QPlainTextEdit:disabled {{
    color: {t.disabled};
}}
QPlainTextEdit#LogView {{
    font-family: "Cascadia Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
}}
QCheckBox {{
    spacing: 8px;
    background-color: transparent;
}}
QTableWidget {{
    background-color: {t.surface};
    alternate-background-color: {t.surface_alt};
    color: {t.text};
    gridline-color: {t.border};
    border: 1px solid {t.border};
    border-radius: 8px;
}}
QTableWidget::item {{
    padding: 5px 6px;
    color: {t.text};
}}
QTableWidget::item:selected {{
    background-color: {t.selection};
    color: {t.text};
}}
QHeaderView::section {{
    background-color: {t.surface_alt};
    color: {t.text_muted};
    padding: 7px 6px;
    border: none;
    border-bottom: 1px solid {t.border};
    font-weight: 600;
}}
QProgressBar {{
    background-color: {t.surface_alt};
    border: none;
    border-radius: 5px;
    min-height: 10px;
    max-height: 10px;
    text-align: center;
    color: {t.text_muted};
}}
QProgressBar::chunk {{
    background-color: {t.accent};
    border-radius: 5px;
}}
QSplitter::handle {{
    background-color: {t.border};
}}
QScrollBar:vertical {{
    background: {t.surface};
    width: 11px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {t.border};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {t.text_muted};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QStatusBar {{
    background-color: {t.surface};
    color: {t.text_muted};
    border-top: 1px solid {t.border};
}}
"""


def apply(app: QApplication, theme: Theme = Theme.DARK) -> None:
    """Apply the theme's style sheet to ``app``."""
    app.setStyleSheet(stylesheet(theme))


def apply_theme_to_app(app: QApplication, theme: Theme) -> None:
    """Apply ``theme`` and refresh custom-painted widgets that do not use QSS.

    Qt style sheets recolor normal controls automatically, but :class:`BoardEditor` paints from
    :class:`ThemeTokens`. The import is deliberately local: the board widget imports this module
    for its default tokens, and a module-level import here would create a cycle.
    """
    apply(app, theme)
    palette = tokens(theme)
    from niko_sweeper.ui.widgets.board_editor import BoardEditor  # noqa: PLC0415

    for widget in app.allWidgets():
        if isinstance(widget, BoardEditor):
            widget.set_tokens(palette)


class ThemeManager:
    """Remember the active theme and apply new ones on request."""

    def __init__(self, theme: Theme = Theme.DARK) -> None:
        self._theme = theme

    @property
    def theme(self) -> Theme:
        """Return the currently selected theme."""
        return self._theme

    def apply(self, app: QApplication, theme: Theme | None = None) -> Theme:
        """Apply ``theme`` (or the remembered theme) and return the active theme."""
        if theme is not None:
            self._theme = theme
        apply(app, self._theme)
        return self._theme
