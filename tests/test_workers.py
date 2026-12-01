from PySide6.QtCore import QEventLoop, QTimer

from ui.workers import TaskManager


def wait_until(predicate, timeout=3000):
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: loop.quit() if predicate() else None)
    timer.start(10)
    QTimer.singleShot(timeout, loop.quit)
    loop.exec()
    timer.stop()


def test_task_manager_runs_and_reports(qapp):
    manager = TaskManager()
    done, logs = [], []
    manager.finished.connect(lambda key, value: done.append((key, value)))
    manager.progress.connect(lambda key, pct, msg: logs.append(pct))
    assert manager.start("t", lambda ctx: 7) is True
    wait_until(lambda: done)
    assert done == [("t", 7)]
    assert manager.busy is False


def test_task_manager_rejects_second_task_and_cancels(qapp):
    manager = TaskManager()
    state = {"stop": False}

    def job(ctx):
        while not ctx.cancelled():
            pass
        return "stopped"

    assert manager.start("a", job)
    assert manager.start("b", lambda ctx: 1) is False
    done = []
    manager.finished.connect(lambda key, value: done.append(value))
    manager.cancel()
    wait_until(lambda: done)
    assert done == ["stopped"]
