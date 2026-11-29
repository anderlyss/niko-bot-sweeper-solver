import importlib

import pytest

pytestmark = pytest.mark.ui


def test_ui_app_imports_without_starting_the_event_loop() -> None:
    module = importlib.import_module("niko_sweeper.ui.app")

    assert callable(module.main)
