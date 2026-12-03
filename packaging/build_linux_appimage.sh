#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  python3 bootstrap.py --check
fi

"$PYTHON_BIN" packaging/generate_icons.py

if ! "$PYTHON_BIN" -c "import PyInstaller" 2>/dev/null; then
  "$PYTHON_BIN" -m pip install pyinstaller
fi

"$PYTHON_BIN" -m PyInstaller --noconfirm --clean packaging/wildmodel.spec

APPDIR="$ROOT/build/WildModelAIStudios.AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" "$APPDIR/usr/share/icons/hicolor/512x512/apps" "$APPDIR/usr/share/applications"

cp -a "$ROOT/dist/WildModelAIStudios/." "$APPDIR/usr/bin/"
if [[ -f "$ROOT/vendor/lib/libxcb-cursor.so.0" ]]; then
  cp -a "$ROOT/vendor/lib/libxcb-cursor.so.0"* "$APPDIR/usr/lib/"
fi

cp "$ROOT/packaging/icons/wildmodel.png" "$APPDIR/wildmodel.png"
cp "$ROOT/packaging/icons/wildmodel.png" "$APPDIR/usr/share/icons/hicolor/512x512/apps/wildmodel.png"

cat > "$APPDIR/wildmodel-ai-studios.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=WildModel AI Studios
Comment=MANAS AUTOMATIONS regional wildlife classifier studio
Exec=WildModelAIStudios
Icon=wildmodel
Categories=Science;Education;
Terminal=false
EOF
cp "$APPDIR/wildmodel-ai-studios.desktop" "$APPDIR/usr/share/applications/wildmodel-ai-studios.desktop"

if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "$APPDIR/wildmodel-ai-studios.desktop"
fi

cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
export LD_LIBRARY_PATH="$HERE/usr/lib:$HERE/usr/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$HERE/usr/bin/WildModelAIStudios" "$@"
EOF
chmod +x "$APPDIR/AppRun"

APPIMAGETOOL="${APPIMAGETOOL:-$(command -v appimagetool || true)}"
if [[ -z "$APPIMAGETOOL" ]]; then
  APPIMAGETOOL="$ROOT/build/appimagetool-x86_64.AppImage"
  if [[ ! -x "$APPIMAGETOOL" ]]; then
    curl -fsSL -o "$APPIMAGETOOL" \
      "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
    chmod +x "$APPIMAGETOOL"
  fi
fi

mkdir -p "$ROOT/dist"
ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run "$APPDIR" "$ROOT/dist/WildModel-AI-Studios-x86_64.AppImage"
chmod +x "$ROOT/dist/WildModel-AI-Studios-x86_64.AppImage"
echo "Built: $ROOT/dist/WildModel-AI-Studios-x86_64.AppImage"
