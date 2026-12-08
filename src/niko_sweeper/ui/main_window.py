"""Main window: sidebar navigation and the stacked screen container."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from uuid import UUID

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.live_analysis import DEFAULT_LIVE_STRATEGY, LiveStrategy
from niko_sweeper.ui.live_overlay import LiveOverlay
from niko_sweeper.ui.preferences import UserPreferences
from niko_sweeper.ui.screens.analytics import AnalyticsScreen
from niko_sweeper.ui.screens.games import GamesScreen
from niko_sweeper.ui.screens.import_screen import ImportScreen
from niko_sweeper.ui.screens.review import ReviewScreen
from niko_sweeper.ui.screens.session import SessionScreen
from niko_sweeper.ui.screens.settings import SettingsScreen
from niko_sweeper.ui.screens.solver import SolverScreen
from niko_sweeper.ui.screens.verify import VerifyScreen

NavigationEntry = tuple[str, str, Callable[[AppContext], QWidget]]
OverlayFactory = Callable[[], LiveOverlay]

NAVIGATION: tuple[NavigationEntry, ...] = (
    ("import", "Import", ImportScreen),
    ("review", "Review", ReviewScreen),
    ("verify", "Verify", VerifyScreen),
    ("games", "Games", GamesScreen),
    ("solver", "Solver", SolverScreen),
    ("analytics", "Analytics", AnalyticsScreen),
    ("session", "Session", SessionScreen),
    ("settings", "Settings", SettingsScreen),
)


class MainWindow(QMainWindow):
    """Application shell with one sidebar button per screen."""

    def __init__(
        self,
        context: AppContext,
        parent: QWidget | None = None,
        *,
        overlay_factory: OverlayFactory | None = None,
    ) -> None:
        super().__init__(parent)
        self.context = context
        self._overlay_factory: OverlayFactory = (
            overlay_factory if overlay_factory is not None else LiveOverlay
        )
        self._live_overlay: LiveOverlay | None = None
        self.setWindowTitle("Niko Sweeper Solver")
        primary_screen = QGuiApplication.primaryScreen()
        if primary_screen is not None:
            available = primary_screen.availableGeometry()
            width = min(1220, max(900, available.width() - 80))
            height = min(820, max(640, available.height() - 80))
        else:
            width, height = 1220, 820
        self.setMinimumSize(900, 640)
        self.resize(width, height)

        central = QWidget(self)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.screens: dict[str, QWidget] = {}
        self.navigation_buttons: dict[str, QPushButton] = {}
        self._keys: list[str] = []
        self.stack = QStackedWidget(central)
        root.addWidget(self._build_sidebar())

        for key, _label, screen_type in NAVIGATION:
            screen = screen_type(context)
            self.screens[key] = screen
            self._keys.append(key)
            self.stack.addWidget(screen)
        root.addWidget(self.stack, 1)

        self.setCentralWidget(central)
        settings = self.screens.get("settings")
        if isinstance(settings, SettingsScreen):
            settings.preferencesSaved.connect(self._on_preferences_saved)
        self.statusBar().showMessage("Ready")
        self.statusBar().setSizeGripEnabled(False)
        verify = self.screens.get("verify")
        if isinstance(verify, VerifyScreen):
            verify.reviewRequested.connect(self.open_review)
        solver = self.screens.get("solver")
        if isinstance(solver, SolverScreen):
            solver.liveModeRequested.connect(self.enter_live_mode)
        self.navigate("import")

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(214)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 20, 14, 18)
        layout.setSpacing(6)

        brand = QLabel("Niko Sweeper")
        brand.setObjectName("SectionTitle")
        layout.addWidget(brand)

        tagline = QLabel("Local round analytics")
        tagline.setProperty("tone", "muted")
        layout.addWidget(tagline)
        layout.addSpacing(16)

        self._button_group = QButtonGroup(self)
        self._button_group.setExclusive(True)
        for index, (key, label, _screen_type) in enumerate(NAVIGATION):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(partial(self.navigate, index))
            self._button_group.addButton(button, index)
            self.navigation_buttons[key] = button
            layout.addWidget(button)

        layout.addStretch(1)
        hint = QLabel("Offline. Your recordings stay on this machine.")
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return sidebar

    def navigate(self, target: int | str) -> None:
        """Show a screen by index or navigation key.

        Args:
            target: A sidebar key such as ``"import"`` or a screen index.

        Raises:
            KeyError: If a string key is unknown.
            IndexError: If an integer index is out of range.
        """
        index = self._keys.index(target) if isinstance(target, str) else target
        if not 0 <= index < len(self._keys):
            raise IndexError(f"no screen at index {index}")
        self.stack.setCurrentIndex(index)
        key = self._keys[index]
        self.navigation_buttons[key].setChecked(True)
        self.statusBar().showMessage(f"{self.navigation_buttons[key].text()} ready")

    @property
    def live_overlay(self) -> LiveOverlay | None:
        """Return the lazily created live overlay, if live mode has been entered."""
        return self._live_overlay

    def enter_live_mode(self, strategy: LiveStrategy | None = None) -> None:
        """Hide the main window and show the always-on-top live overlay.

        The overlay is created once and reused. Its strategy is refreshed on every entry, so a
        selection made after a previous live session is applied. Hiding the main window keeps its
        state and makes the room for the small overlay; it is not destroyed.

        Args:
            strategy: Live strategy for overlay scans; defaults to H8-aware 200.
        """
        if self._live_overlay is None:
            self._live_overlay = self._overlay_factory()
            self._live_overlay.exitRequested.connect(self.exit_live_mode)
        self._live_overlay.set_strategy(strategy or DEFAULT_LIVE_STRATEGY)
        self.hide()
        self._live_overlay.show()
        self._live_overlay.start_scanning()

    def exit_live_mode(self) -> None:
        """Close the overlay and restore the main window."""
        if self._live_overlay is not None:
            self._live_overlay.stop_scanning()
            self._live_overlay.close()
        self.show()
        self.raise_()
        self.activateWindow()

    def _on_preferences_saved(self, preferences: UserPreferences) -> None:
        analytics = self.screens.get("analytics")
        if isinstance(analytics, AnalyticsScreen):
            analytics.apply_preferences(preferences)

    def open_review(self, game_id: UUID) -> bool:
        """Show every game in Review and select ``game_id``.

        Args:
            game_id: Game the user wants to fix.

        Returns:
            ``True`` when Review was available and navigated to, otherwise ``False``.
        """
        screen = self.screens.get("review")
        if not isinstance(screen, ReviewScreen):
            return False
        screen.show_all_checkbox.setChecked(True)
        screen.refresh(select_id=game_id)
        self.navigate("review")
        return True
