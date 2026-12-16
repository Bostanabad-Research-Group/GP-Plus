"""Console feedback while GP+ works: a spinner and a one-line bar for training restarts.

Both are drawn by a small thread in the main process. Training workers never write to the console,
so the output stays clean when restarts run in parallel processes.

On an interactive terminal the line redraws in place about ten times a second. Anywhere else (a
file, a pipe such as the GP+ GUI's console, CI logs) nothing is animated: a plain line is printed
at the start, after each finished restart and at the end, so logs don't fill up with spinner frames.

Examples::

    from gpplus.utils import Spinner

    with Spinner("Fitting models"):
        fit(...)

    trainer = GPTrainer(model, num_inits=32, progress=True)  # uses RestartProgress
"""

import math
import shutil
import sys
import threading
import time
from typing import Optional, TextIO

_UNICODE_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_ASCII_FRAMES = "|/-\\"


def _is_interactive(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError, OSError):  # closed or replaced streams
        return False


def _supports_unicode(stream) -> bool:
    encoding = getattr(stream, "encoding", None) or "ascii"
    try:
        (_UNICODE_FRAMES + "█░·").encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def _format_elapsed(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


class Spinner:
    """Show that something is running: ``⠹ Fitting models  00:07``.

    Use it as a context manager (or call :meth:`start` and :meth:`stop`). Stopping always clears the
    line, also when the block raises or is interrupted with Ctrl+C.

    Args:
        message: what is being done.
        stream: where to write; defaults to ``sys.stderr`` at the time the spinner starts.
        enabled: ``False`` makes every method a no-op, so callers need no ``if``.
        interval: seconds between redraws on an interactive terminal.
    """

    def __init__(
        self,
        message: str = "Working",
        stream: Optional[TextIO] = None,
        enabled: bool = True,
        interval: float = 0.1,
    ):
        self.message = message
        self.enabled = enabled
        self.interval = interval
        self._stream = stream
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._frame = 0
        self._last_len = 0
        self._t0 = 0.0
        self.interactive = False

    # ------------------------------------------------------------------ public
    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._t0 if self._t0 else 0.0

    def start(self) -> "Spinner":
        if not self.enabled or self._running:
            return self
        self.stream = self._stream if self._stream is not None else sys.stderr
        self.interactive = _is_interactive(self.stream)
        self._frames = _UNICODE_FRAMES if _supports_unicode(self.stream) else _ASCII_FRAMES
        self._sep = " · " if self._frames is _UNICODE_FRAMES else " | "
        self._t0 = time.perf_counter()
        self._stop_event.clear()
        self._running = True
        if self.interactive:
            self._draw()
            self._thread = threading.Thread(target=self._spin, name="gpplus-spinner", daemon=True)
            self._thread.start()
        else:
            self._write_line(self._start_text())
        return self

    def stop(self, final: Optional[str] = None) -> None:
        """Stop and clear the line, then print ``final`` (if given) on a line of its own."""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._lock:
            if self.interactive and self._last_len:
                self._safe_write("\r" + " " * self._last_len + "\r")
                self._last_len = 0
        if final:
            self._write_line(final)

    def __enter__(self) -> "Spinner":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._running:  # disabled, or already stopped
            return False
        if exc_type is None:
            self.stop(self._done_text())
        elif issubclass(exc_type, KeyboardInterrupt):
            self.stop(f"{self.message}: interrupted after {_format_elapsed(self.elapsed)}")
        else:
            self.stop(f"{self.message}: failed after {_format_elapsed(self.elapsed)}")
        return False  # never swallow the exception

    # ------------------------------------------------------ text (subclassed)
    def _status(self) -> str:
        return self.message

    def _start_text(self) -> str:
        return f"{self.message}..."

    def _done_text(self) -> str:
        return f"{self.message}: done in {_format_elapsed(self.elapsed)}"

    # ---------------------------------------------------------------- drawing
    def _spin(self) -> None:
        while not self._stop_event.wait(self.interval):
            self._frame += 1
            self._draw()

    def _draw(self) -> None:
        frame = self._frames[self._frame % len(self._frames)]
        text = f"{frame} {self._status()}  {_format_elapsed(self.elapsed)}"
        # Longer than the terminal, the line would wrap and "\r" could no longer redraw it.
        width = shutil.get_terminal_size((80, 20)).columns - 1
        if len(text) > width:
            text = text[: max(1, width - 1)] + "…" if self._frames is _UNICODE_FRAMES else text[:width]
        with self._lock:
            if not self._running:
                return
            pad = " " * max(0, self._last_len - len(text))
            self._safe_write("\r" + text + pad)
            self._last_len = len(text)

    def _write_line(self, text: str) -> None:
        with self._lock:
            self._safe_write(text + "\n")

    def _safe_write(self, text: str) -> None:
        # The console is a nicety: a closed or broken stream must never stop training.
        try:
            self.stream.write(text)
            self.stream.flush()
        except (ValueError, OSError, UnicodeEncodeError):
            pass


class RestartProgress(Spinner):
    """One line for all training restarts, safe when they run in parallel.

    ``⠼ Training  5/16 restarts [██████░░░░░░░░░░░░░░]  31% · best loss -42.1873  00:12``

    The spinner keeps turning while restarts run, so the line shows that work is going on even
    before the first restart finishes. Call :meth:`update` with each run result as it comes back;
    results only need a ``loss`` key (``None`` or an ``error`` key marks a failed run).
    """

    def __init__(
        self,
        total: int,
        message: str = "Training",
        stream: Optional[TextIO] = None,
        enabled: bool = True,
        interval: float = 0.1,
        bar_width: int = 20,
    ):
        super().__init__(message=message, stream=stream, enabled=enabled, interval=interval)
        self.total = max(0, int(total))
        self.bar_width = bar_width
        self.done = 0
        self.failed = 0
        self.best_loss = math.inf

    def update(self, result: Optional[dict] = None) -> None:
        if not self.enabled:
            return
        loss = None if not result else result.get("loss")
        with self._lock:
            self.done += 1
            if not result or result.get("error") is not None or loss is None:
                self.failed += 1
            elif loss < self.best_loss:
                self.best_loss = float(loss)
        if not self._running:
            return
        if self.interactive:
            self._draw()
        else:
            self._write_line(f"{self.message}: restart {self.done}/{self.total} finished{self._sep}{self._summary()}")

    def _summary(self) -> str:
        best = "best loss -" if math.isinf(self.best_loss) else f"best loss {self.best_loss:.4f}"
        failed = f"{self._sep}{self.failed} failed" if self.failed else ""
        return best + failed

    def _status(self) -> str:
        fraction = self.done / self.total if self.total else 1.0
        filled = int(round(fraction * self.bar_width))
        full, empty = ("█", "░") if self._frames is _UNICODE_FRAMES else ("#", "-")
        bar = full * filled + empty * (self.bar_width - filled)
        return (
            f"{self.message}  {self.done}/{self.total} restarts [{bar}] {fraction:4.0%}"
            f"{self._sep}{self._summary()}"
        )

    def _start_text(self) -> str:
        return f"{self.message}: {self.total} restarts started"

    def _done_text(self) -> str:
        return (
            f"{self.message}: {self.done}/{self.total} restarts finished in "
            f"{_format_elapsed(self.elapsed)}{self._sep}{self._summary()}"
        )
