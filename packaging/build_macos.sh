#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  python3 bootstrap.py --check
fi

"$PYTHON_BIN" packaging/generate_icons.py

if command -v iconutil >/dev/null 2>&1; then
  iconutil -c icns packaging/icons/wildmodel.iconset -o packaging/icons/wildmodel.icns
fi

if ! "$PYTHON_BIN" -c "import PyInstaller" 2>/dev/null; then
  "$PYTHON_BIN" -m pip install pyinstaller
fi

"$PYTHON_BIN" -m PyInstaller --noconfirm --clean packaging/wildmodel.spec

mkdir -p "$ROOT/dist/dmg_stage"
rm -rf "$ROOT/dist/dmg_stage/"*
cp -R "$ROOT/dist/WildModel AI Studios.app" "$ROOT/dist/dmg_stage/"
ln -s /Applications "$ROOT/dist/dmg_stage/Applications"

DMG_OUT="$ROOT/dist/WildModel-AI-Studios-macOS.dmg"
rm -f "$DMG_OUT"
hdiutil create -volname "WildModel AI Studios" -srcfolder "$ROOT/dist/dmg_stage" -ov -format UDZO "$DMG_OUT"
rm -rf "$ROOT/dist/dmg_stage"
echo "Built: $DMG_OUT"
