"""First-run dependency bootstrapper and optional AI pack installer.

Works in two contexts:
1. Source launch (via run.sh / run.bat / run.command / python bootstrap.py):
   creates `.venv` if needed and installs `requirements.txt` on first run.
2. Packaged app (.exe / .app / .AppImage) or in-app setup:
   mounts a per-user `ml_env` site-packages folder and can install the optional
   YOLO11 + PyTorch stack (`requirements-train.txt`) with live progress.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from project import PROJECT_DIR, resource_dir, user_data_dir

CORE_IMPORTS = (
    ("PySide6", "PySide6-Essentials==6.12.0"),
    ("pyinaturalist", "pyinaturalist>=0.20"),
    ("cv2", "opencv-python-headless>=4.10"),
    ("PIL", "Pillow>=10"),
    ("numpy", "numpy>=1.26"),
    ("requests", "requests>=2.31"),
)

AI_PACKAGES = ("ultralytics>=8.3", "torch>=2.2", "torchvision>=0.17")
MEGADETECTOR_PACKAGE = "pytorchwildlife"


def _can_import(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def ml_site_packages_dir() -> Path:
    """Per-user writable directory for optional ML packages when running frozen."""
    return user_data_dir() / "ml_env"


def attach_ml_site_packages() -> Path | None:
    """Prepend `ml_env` to `sys.path` if it exists so post-install ML works."""
    target = ml_site_packages_dir()
    if not target.is_dir():
        return None
    target_str = str(target)
    if target_str not in sys.path:
        sys.path.insert(0, target_str)
    # Ensure Windows/macOS/Linux dynamic libs inside torch/cv2 resolve too.
    torch_lib = target / "torch" / "lib"
    if torch_lib.is_dir() and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(torch_lib))
        except OSError:
            pass
    return target


def missing_core_packages() -> list[str]:
    return [pkg for mod, pkg in CORE_IMPORTS if not _can_import(mod)]


def ai_pack_installed() -> bool:
    attach_ml_site_packages()
    return _can_import("ultralytics") and _can_import("torch")


def venv_python(root: Path = PROJECT_DIR) -> Path:
    venv = Path(root) / ".venv"
    if sys.platform == "win32":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def ensure_core_venv(
    root: Path = PROJECT_DIR,
    base_python: str | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Create `.venv` and install `requirements.txt` on first run if needed."""
    root = Path(root)
    py = venv_python(root)
    req = root / "requirements.txt"
    marker = root / ".venv" / ".core_installed"

    if not py.exists():
        host = base_python or sys.executable
        log("[WildModel AI Studios] First-time setup: creating .venv…")
        subprocess.check_call([host, "-m", "venv", str(root / ".venv")])

    check_code = (
        "import importlib.util, sys; "
        "mods = ('PySide6', 'pyinaturalist', 'cv2', 'PIL', 'numpy', 'requests'); "
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]; "
        "sys.exit(0 if not missing else 1)"
    )
    probe = subprocess.run([str(py), "-c", check_code], check=False)
    if probe.returncode != 0 or not marker.exists():
        if not req.exists():
            raise FileNotFoundError(f"Missing requirements file: {req}")
        log("[WildModel AI Studios] Installing core requirements (first-time run)…")
        subprocess.check_call([str(py), "-m", "pip", "install", "--upgrade", "pip"])
        subprocess.check_call([str(py), "-m", "pip", "install", "-r", str(req)])
        marker.write_text("ok\n", encoding="utf-8")
        log("[WildModel AI Studios] Core dependencies installed.")
    return py


def _find_host_python() -> list[str] | None:
    """Find a real Python interpreter on PATH when running inside a frozen bundle."""
    candidates = (
        [["py", "-3"], ["python"], ["python3"]]
        if sys.platform == "win32"
        else [["python3"], ["python"]]
    )
    for cmd in candidates:
        exe = shutil.which(cmd[0])
        if not exe:
            continue
        probe = subprocess.run(
            [exe, *cmd[1:], "-m", "pip", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return [exe, *cmd[1:]]
    return None


def build_ai_install_command(
    include_megadetector: bool = False,
    frozen: bool | None = None,
) -> tuple[list[str], Path | None]:
    """Return `(command, target_dir)` for installing the optional AI pack."""
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    packages = list(AI_PACKAGES)
    if include_megadetector:
        packages.append(MEGADETECTOR_PACKAGE)

    if not is_frozen:
        return [sys.executable, "-m", "pip", "install", *packages], None

    target = ml_site_packages_dir()
    uv_bin = shutil.which("uv")
    if uv_bin:
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        return [
            uv_bin,
            "pip",
            "install",
            "--python",
            py_ver,
            "--target",
            str(target),
            *packages,
        ], target

    host_py = _find_host_python()
    if host_py:
        return [
            *host_py,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--target",
            str(target),
            *packages,
        ], target

    raise RuntimeError(
        "Automatic AI Pack install inside the standalone app needs either 'uv' or "
        "Python 3 with pip installed on your system. Install Python 3.12+ or 'uv', "
        "then click Retry."
    )


def install_ai_pack(
    progress: Callable[[int, str], None] | None = None,
    log: Callable[[str, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    include_megadetector: bool = False,
    runner: Callable[..., subprocess.Popen] = subprocess.Popen,
) -> Path | None:
    """Install `ultralytics` + `torch` (+ optional `pytorchwildlife`) with live logs."""
    prog = progress or (lambda pct, msg: None)
    emit_log = log or (lambda lvl, msg: None)
    is_cancelled = cancelled or (lambda: False)

    cmd, target = build_ai_install_command(include_megadetector=include_megadetector)
    if target is not None:
        target.mkdir(parents=True, exist_ok=True)

    prog(5, "Starting AI Pack installation…")
    emit_log("INFO", f"Running: {' '.join(cmd)}")

    proc = runner(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    pct = 10
    try:
        if proc.stdout is not None:
            for raw in proc.stdout:
                if is_cancelled():
                    proc.terminate()
                    raise RuntimeError("AI Pack installation cancelled.")
                line = raw.strip()
                if not line:
                    continue
                emit_log("INFO", line)
                lower = line.lower()
                if "collecting" in lower:
                    pct = min(45, pct + 5)
                elif "downloading" in lower:
                    pct = min(75, pct + 4)
                elif "installing collected" in lower:
                    pct = 85
                elif "successfully installed" in lower:
                    pct = 98
                prog(pct, line[:90])
        code = proc.wait()
    except Exception:
        if proc.poll() is None:
            proc.terminate()
        raise

    if code != 0:
        raise RuntimeError(
            f"AI Pack installation failed (exit {code}). Check your internet connection and disk space."
        )

    attach_ml_site_packages()
    prog(100, "AI Pack ready.")
    emit_log("OK", "YOLO11 + PyTorch installed and ready.")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Ensure core venv only; do not launch GUI")
    parser.add_argument("--install-ai", action="store_true", help="Install optional YOLO11 + PyTorch stack")
    parser.add_argument("--megadetector", action="store_true", help="Include pytorchwildlife in --install-ai")
    args, remainder = parser.parse_known_args(argv)

    py = ensure_core_venv(PROJECT_DIR)
    if args.install_ai:
        req_train = resource_dir() / "requirements-train.txt"
        print(f"[WildModel AI Studios] Installing AI Pack from {req_train}…")
        subprocess.check_call([str(py), "-m", "pip", "install", "-r", str(req_train)])
        if args.megadetector:
            subprocess.check_call([str(py), "-m", "pip", "install", MEGADETECTOR_PACKAGE])
    if args.check:
        return 0

    env = dict(os.environ)
    vendor_lib = PROJECT_DIR / "vendor" / "lib"
    if sys.platform.startswith("linux") and vendor_lib.is_dir():
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{vendor_lib}:{prev}" if prev else str(vendor_lib)
    os.execvpe(str(py), [str(py), str(PROJECT_DIR / "app.py"), *remainder], env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
