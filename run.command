#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python -c "import PySide6, pyinaturalist, cv2, PIL, numpy, requests" 2>/dev/null; then
  PYTHON_BIN="${PYTHON:-$(command -v python3 || command -v python)}"
  exec "$PYTHON_BIN" bootstrap.py "$@"
fi

exec .venv/bin/python app.py "$@"
