# -*- mode: python ; coding: utf-8 -*-
"""Lean PyInstaller spec for TNT Ballistics Calculator (portable Windows --onedir folder).

Supports two build flavors from the same spec:
- Default (`TNT_PURE_RELEASE` unset): full build -> `dist/TNT弹道计算器/TNT弹道计算器.exe` (+ `_internal/`)
- Pure redistribution (`TNT_PURE_RELEASE=1`): stripped build (no match recording, no debug screenshots/logs) -> `dist/TNT弹道计算器_纯净版/TNT弹道计算器_纯净版.exe` (+ `_internal/`)
"""

import os
from pathlib import Path

from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.building.build_main import Analysis

PURE_RELEASE = os.environ.get("TNT_PURE_RELEASE", "").strip().lower() in ("1", "true", "yes", "on")
APP_EXE_NAME = "TNT弹道计算器_纯净版" if PURE_RELEASE else "TNT弹道计算器"

EXTRA_DATAS = []
if PURE_RELEASE:
    flag_path = Path("build") / "pure_release.flag"
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    flag_path.write_text("pure_release\n", encoding="utf-8")
    EXTRA_DATAS.append((str(flag_path), "assets"))

EXCLUDES = [
    "pytest",
    "PIL",
    "tkinter",
    "unittest",
    "email",
    "http",
    "xmlrpc",
    "pydoc",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtSql",
    "PySide6.QtNetwork",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtTest",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPrintSupport",
    "PySide6.QtDBus",
]

a = Analysis(
    ["run.py"],
    pathex=["."],
    binaries=[],
    datas=[
        ("assets/app_icon.ico", "assets"),
        ("assets/ui", "assets/ui"),
        ("assets/templates", "assets/templates"),
        ("tnt_calc/assets/tnt_minimap_seg.onnx", "tnt_calc/assets"),
        *EXTRA_DATAS,
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=1,
)

# Strip bulky unused Qt translations/plugins not needed by pure QtWidgets app
DROP_PREFIXES = (
    "PySide6/translations/",
    "PySide6/plugins/tls/",
    "PySide6/plugins/networkinformation/",
    "PySide6/plugins/sqldrivers/",
    "PySide6/plugins/multimedia/",
    "PySide6/plugins/position/",
    "PySide6/plugins/sensors/",
    "PySide6/plugins/generic/",
    "PySide6/plugins/platforminputcontexts/",
    "PySide6/plugins/texttospeech/",
    "PySide6/plugins/virtualkeyboard/",
)
DROP_DLLS = (
    "opengl32sw.dll",
    "qt6pdf.dll",
    "qt6qml.dll",
    "qt6quick.dll",
    "qt6network.dll",
    "qt6virtualkeyboard.dll",
    "d3dcompiler_47.dll",
)

def _keep_entry(entry):
    name = entry[0].replace("\\", "/")
    low = name.lower()
    if any(low.startswith(p.lower()) for p in DROP_PREFIXES):
        return False
    base = low.rsplit("/", 1)[-1]
    if base in DROP_DLLS:
        return False
    return True

a.binaries = [b for b in a.binaries if _keep_entry(b)]
a.datas = [d for d in a.datas if _keep_entry(d)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_EXE_NAME,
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
    icon="assets/app_icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_EXE_NAME,
)
