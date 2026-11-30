# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-dir build for the Windows desktop app.

Run from the repository root:
    uv run pyinstaller packaging/NikoSweeper.spec --noconfirm --clean

The output is ``dist/NikoSweeper/NikoSweeper.exe``. The directory is intentional: the app
bundles Qt, SciPy, matplotlib, PyAV/OpenCV, RapidOCR and ONNX Runtime; one-file startup would
unpack hundreds of megabytes on every launch.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

# SPECPATH differs between PyInstaller versions: it may be the spec file or its directory.
# Find the project root by walking up to the real app entry point instead of assuming depth.
_SPEC_PATH = Path(SPECPATH).resolve()
_SEARCH_ROOT = _SPEC_PATH if _SPEC_PATH.is_dir() else _SPEC_PATH.parent
for _candidate in (_SEARCH_ROOT, *_SEARCH_ROOT.parents):
    if (_candidate / "src" / "niko_sweeper" / "ui" / "app.py").is_file():
        PROJECT_ROOT = _candidate
        break
else:
    raise RuntimeError(f"could not locate project root from SPECPATH={SPECPATH!r}")
SRC = PROJECT_ROOT / "src"

datas = []
binaries = []
hiddenimports = []

# These packages have data files, plugins, compiled extensions or dynamically imported
# backends that PyInstaller's default hooks can miss. collect_all is intentionally broad;
# the one-dir output is large but the desktop app needs the full local vision stack.
for package in (
    "PySide6",
    "pyqtgraph",
    "matplotlib",
    "PIL",
    "scipy",
    "numpy",
    "pandas",
    "statsmodels",
    "duckdb",
    "av",
    "cv2",
    "rapidocr_onnxruntime",
    "onnxruntime",
):
    try:
        package_datas, package_binaries, package_hidden = collect_all(package)
    except Exception:
        # Optional packages should not make the spec unreadable; the Windows workflow installs
        # all extras and a missing package will still fail loudly at runtime.
        continue
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

hiddenimports += collect_submodules("niko_sweeper")

icon_path = PROJECT_ROOT / "packaging" / "app_icon.ico"
icon_png = PROJECT_ROOT / "packaging" / "app_icon.png"
if icon_path.exists():
    datas.append((str(icon_path), "."))
if icon_png.exists():
    datas.append((str(icon_png), "."))

a = Analysis(
    [str(SRC / "niko_sweeper" / "ui" / "app.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "tests",
        "hypothesis",
        "mypy",
        "ruff",
        "IPython",
        "tkinter",
        "numba",
        "PySide6.scripts",
        "matplotlib.tests",
        "pandas.tests",
        "pyqtgraph.opengl",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

version_file = PROJECT_ROOT / "packaging" / "windows_version.txt"
# The icon is committed, so local and CI builds both pick it up. Keep the fallback so a
# checkout without the binary icon still builds.
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="NikoSweeper",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon_path) if icon_path.exists() else None,
    version=str(version_file) if sys.platform == "win32" and version_file.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="NikoSweeper",
)
