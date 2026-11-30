"""Desktop application bootstrap and entry point."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from niko_sweeper import __version__
from niko_sweeper.config import Settings
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.main_window import MainWindow
from niko_sweeper.ui.theme import ThemeManager, apply_theme_to_app

_VERSION_FLAG = "--version"
_SMOKE_FLAG = "--smoke"


def _runtime_settings() -> Settings:
    """Return settings, using a writable per-user data directory when frozen.

    A packaged Windows app usually lives in a read-only or shared folder. Unless the user
    explicitly supplies ``NIKO_DATA_DIR``/``NIKO_DATABASE_URL``, keep runtime data under
    ``%LOCALAPPDATA%\\NikoSweeper`` (or the platform equivalent).
    """
    if (
        getattr(sys, "frozen", False)
        and "NIKO_DATA_DIR" not in os.environ
        and "NIKO_DATABASE_URL" not in os.environ
    ):
        base = (
            Path(
                os.environ.get(
                    "LOCALAPPDATA",
                    str(Path.home() / ".local" / "share"),
                )
            )
            / "NikoSweeper"
        )
        return Settings(
            data_dir=base,
            database_url=f"sqlite:///{(base / 'niko.db').as_posix()}",
        )
    return Settings()


def _window_icon_path() -> Path | None:
    """Return the committed window icon, from the bundle or the source tree."""
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", ""))
        for name in ("app_icon.png", "app_icon.ico"):
            candidate = base / name
            if candidate.is_file():
                return candidate
        return None
    root = Path(__file__).resolve().parents[3]
    for candidate in (root / "packaging" / "app_icon.png", root / "packaging" / "app_icon.ico"):
        if candidate.is_file():
            return candidate
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Start the Qt application and run the event loop.

    ``--version`` prints the build version and exits without starting Qt. ``--smoke`` creates
    the window with the offscreen platform, processes one event cycle, and exits; CI uses it to
    prove a packaged executable can start.

    Args:
        argv: Command-line arguments; defaults to :data:`sys.argv`.

    Returns:
        The process exit code from the Qt event loop, or 0 for version/smoke modes.
    """
    arguments = list(argv) if argv is not None else sys.argv
    if _VERSION_FLAG in arguments:
        print(f"NikoSweeper {__version__}")
        return 0
    smoke = _SMOKE_FLAG in arguments
    qt_arguments = [argument for argument in arguments if argument not in {_SMOKE_FLAG}]
    if smoke:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(qt_arguments)
    app.setApplicationName("Niko Sweeper Solver")
    app.setApplicationDisplayName("Niko Sweeper Solver")
    app.setOrganizationName("Niko Sweeper")
    app.setOrganizationDomain("niko-sweeper.local")
    icon_path = _window_icon_path()
    if icon_path is not None:
        app.setWindowIcon(QIcon(str(icon_path)))

    context = AppContext(_runtime_settings())
    theme = context.preferences.theme
    ThemeManager().apply(app, theme)
    app.aboutToQuit.connect(context.dispose)

    window = MainWindow(context)
    apply_theme_to_app(app, theme)
    window.show()
    if smoke:
        app.processEvents()
        window.close()
        context.dispose()
        return 0
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
