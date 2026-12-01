"""One background task at a time, with signals safe for the UI thread."""

from __future__ import annotations

import threading
import traceback

from PySide6.QtCore import QObject, QThread, Signal, Slot

from project import TaskContext


class _Worker(QObject):
    done = Signal(str, object)
    failed = Signal(str, str, str)
    progress = Signal(str, int, str)
    log = Signal(str, str)
    event = Signal(str, str, object)

    def __init__(self, key: str, fn, stop_event: threading.Event) -> None:
        super().__init__()
        self.key = key
        self.fn = fn
        self.stop_event = stop_event

    @Slot()
    def run(self) -> None:
        context = TaskContext(
            progress=lambda percent, message: self.progress.emit(
                self.key, int(percent), str(message)
            ),
            log=lambda level, message: self.log.emit(str(level), str(message)),
            emit=lambda name, payload: self.event.emit(
                self.key, str(name), payload
            ),
            cancelled=self.stop_event.is_set,
        )
        try:
            result = self.fn(context)
        except Exception as exc:  # the UI gets a readable message, the log gets detail
            self.failed.emit(
                self.key,
                str(exc) or exc.__class__.__name__,
                traceback.format_exc(),
            )
        else:
            self.done.emit(self.key, result)


class TaskManager(QObject):
    busyChanged = Signal(bool)
    progress = Signal(str, int, str)
    log = Signal(str, str)
    event = Signal(str, str, object)
    finished = Signal(str, object)
    failed = Signal(str, str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._busy = False
        self._thread: QThread | None = None
        self._worker: _Worker | None = None
        self._stop_event: threading.Event | None = None

    @property
    def busy(self) -> bool:
        return self._busy

    def start(self, key: str, fn) -> bool:
        if self._busy:
            return False
        self._busy = True
        self._stop_event = threading.Event()
        thread = QThread(self)
        worker = _Worker(key, fn, self._stop_event)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self.progress)
        worker.log.connect(self.log)
        worker.event.connect(self.event)
        worker.done.connect(self._handle_done)
        worker.failed.connect(self._handle_failed)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._cleanup)
        self._thread = thread
        self._worker = worker
        self.busyChanged.emit(True)
        thread.start()
        return True

    def cancel(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()

    @Slot(str, object)
    def _handle_done(self, key: str, result) -> None:
        self._busy = False
        self.busyChanged.emit(False)
        self.finished.emit(key, result)
        if self._thread is not None:
            self._thread.quit()

    @Slot(str, str, str)
    def _handle_failed(self, key: str, message: str, detail: str) -> None:
        self._busy = False
        self.busyChanged.emit(False)
        self.failed.emit(key, message, detail)
        if self._thread is not None:
            self._thread.quit()

    @Slot()
    def _cleanup(self) -> None:
        self._thread = None
        self._worker = None
        self._stop_event = None
