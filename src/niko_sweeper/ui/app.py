"""Desktop application bootstrap and entry point."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from PySide6.QtWidgets import QApplication

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.main_window import MainWindow
from niko_sweeper.ui.theme import ThemeManager, apply_theme_to_app


def main(argv: Sequence[str] | None = None) -> int:
    """Start the Qt application and run the event loop.

    Args:
        argv: Command-line arguments; defaults to :data:`sys.argv`.

    Returns:
        The process exit code from the Qt event loop.
    """
    arguments = list(argv) if argv is not None else sys.argv
    app = QApplication(arguments)
    app.setApplicationName("Niko Sweeper Solver")
    app.setApplicationDisplayName("Niko Sweeper Solver")
    app.setOrganizationName("Niko Sweeper")
    app.setOrganizationDomain("niko-sweeper.local")

    context = AppContext()
    theme = context.preferences.theme
    ThemeManager().apply(app, theme)
    app.aboutToQuit.connect(context.dispose)

    window = MainWindow(context)
    apply_theme_to_app(app, theme)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
