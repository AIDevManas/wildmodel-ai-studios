import sys
from pathlib import Path

import pytest

import bootstrap
import project
from tests.test_fetch_page import FakeRunner
from ui.setup_dialog import FirstRunDialog


def test_frozen_workspace_and_resource_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("WILDMODEL_WORKSPACE", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "bundle"), raising=False)
    monkeypatch.setattr(project, "user_data_dir", lambda: tmp_path / "appdata")

    assert project.resource_dir() == tmp_path / "bundle"
    assert project.default_workspace_dir() == tmp_path / "appdata" / "wildlife_project"

    monkeypatch.setenv("WILDMODEL_WORKSPACE", str(tmp_path / "custom_ws"))
    assert project.default_workspace_dir() == tmp_path / "custom_ws"


def test_attach_ml_site_packages_prepends_existing_dir(tmp_path, monkeypatch):
    ml_dir = tmp_path / "ml_env"
    ml_dir.mkdir()
    monkeypatch.setattr(bootstrap, "ml_site_packages_dir", lambda: ml_dir)
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != str(ml_dir)])

    attached = bootstrap.attach_ml_site_packages()
    assert attached == ml_dir
    assert sys.path[0] == str(ml_dir)


def test_build_ai_install_command_for_source_and_frozen(tmp_path, monkeypatch):
    cmd, target = bootstrap.build_ai_install_command(include_megadetector=True, frozen=False)
    assert cmd[:3] == [sys.executable, "-m", "pip"]
    assert "ultralytics>=8.3" in cmd
    assert "pytorchwildlife" in cmd
    assert target is None

    ml_dir = tmp_path / "ml_env"
    monkeypatch.setattr(bootstrap, "ml_site_packages_dir", lambda: ml_dir)
    monkeypatch.setattr(bootstrap.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    frozen_cmd, frozen_target = bootstrap.build_ai_install_command(frozen=True)
    assert frozen_cmd[0] == "/usr/bin/uv"
    assert str(ml_dir) in frozen_cmd
    assert frozen_target == ml_dir


def test_install_ai_pack_streams_progress_and_handles_exit_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bootstrap, "build_ai_install_command", lambda include_megadetector=False: (["pip", "install"], tmp_path / "ml")
    )
    monkeypatch.setattr(bootstrap, "attach_ml_site_packages", lambda: tmp_path / "ml")

    class FakeProc:
        def __init__(self, code=0):
            self.stdout = iter(["Collecting ultralytics\n", "Downloading torch\n", "Successfully installed\n"])
            self._code = code

        def poll(self):
            return self._code

        def wait(self):
            return self._code

        def terminate(self):
            pass

    seen_progress = []
    target = bootstrap.install_ai_pack(
        progress=lambda pct, msg: seen_progress.append((pct, msg)),
        runner=lambda *a, **kw: FakeProc(0),
    )
    assert target == tmp_path / "ml"
    assert seen_progress[-1][0] == 100

    with pytest.raises(RuntimeError, match="exit 1"):
        bootstrap.install_ai_pack(runner=lambda *a, **kw: FakeProc(1))


def test_first_run_dialog_runs_mocked_installer(qapp, monkeypatch):
    state = {"installed": False}
    monkeypatch.setattr("ui.setup_dialog.ai_pack_installed", lambda: state["installed"])

    def fake_install(progress=None, log=None, cancelled=None, include_megadetector=False):
        progress(50, "Installing…")
        log("INFO", "Mock install complete")
        state["installed"] = True
        return None

    from project import TaskContext

    class EmittingRunner(FakeRunner):
        def start(self, key, fn):
            self.calls.append(key)
            ctx = TaskContext(
                progress=lambda pct, msg: self.progress.emit(key, pct, msg),
                log=lambda lvl, msg: self.log.emit(lvl, msg),
            )
            result = fn(ctx)
            self.finished.emit(key, result)
            return True

    dialog = FirstRunDialog(runner=EmittingRunner(), install_fn=fake_install)
    emitted = []
    dialog.aiPackInstalled.connect(lambda: emitted.append(True))
    dialog.install_button.click()

    assert len(emitted) == 1
    assert dialog.ai_pill.text() == "Installed"
    assert "Mock install complete" in dialog.console.toPlainText()
