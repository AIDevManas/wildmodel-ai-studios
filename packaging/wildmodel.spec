# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for MANAS AUTOMATIONS — WildModel AI Studios."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
ICONS = ROOT / "packaging" / "icons"

datas = [
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "requirements.txt"), "."),
    (str(ROOT / "requirements-train.txt"), "."),
]

binaries = []
if sys.platform.startswith("linux"):
    xcb_cursor = ROOT / "vendor" / "lib" / "libxcb-cursor.so.0"
    if xcb_cursor.exists():
        binaries.append((str(xcb_cursor), "."))

hiddenimports = [
    "pyinaturalist",
    "requests",
    "cv2",
    "PIL",
    "numpy",
    "PySide6.QtSvg",
]

excludes = [
    "torch",
    "torchvision",
    "ultralytics",
    "PytorchWildlife",
    "pytest",
    "tkinter",
    "matplotlib",
]

icon_file = None
if sys.platform == "win32" and (ICONS / "wildmodel.ico").exists():
    icon_file = str(ICONS / "wildmodel.ico")
elif sys.platform == "darwin" and (ICONS / "wildmodel.icns").exists():
    icon_file = str(ICONS / "wildmodel.icns")
elif (ICONS / "wildmodel.png").exists():
    icon_file = str(ICONS / "wildmodel.png")

a = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

if sys.platform == "win32":
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="WildModel-AI-Studios",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon=icon_file,
    )
elif sys.platform == "darwin":
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="WildModel AI Studios",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon=icon_file,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="WildModel AI Studios",
    )
    app = BUNDLE(
        coll,
        name="WildModel AI Studios.app",
        icon=icon_file,
        bundle_identifier="com.manasautomations.wildmodelaistudios",
        info_plist={
            "CFBundleName": "WildModel AI Studios",
            "CFBundleDisplayName": "WildModel AI Studios",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
        },
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="WildModelAIStudios",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon=icon_file,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="WildModelAIStudios",
    )
