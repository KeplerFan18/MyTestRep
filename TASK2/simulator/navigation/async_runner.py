"""Asynchronous navigation wrapper.

The simulator loop submits frames to the navigation system and continues at the
simulation rate. The navigation plugin runs in a background thread and publishes
its latest lat/lon estimate. If the plugin is slower than 30 fps, frames are
dropped instead of stalling the simulator.
"""
from __future__ import annotations

import threading
import traceback
from queue import Empty, Queue

from .base import NavigationInput, NavigationSystem


class AsyncNavigationSystem(NavigationSystem):
    def __init__(self, inner: NavigationSystem, max_queue: int = 1):
        self.inner = inner
        self.name = getattr(inner, "name", "async")
        self.q: Queue[NavigationInput] = Queue(maxsize=max_queue)
        self._latest: tuple[float, float] | None = None
        self._latest_geometry: list[dict] | None = None
        self._error: str | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, inp: NavigationInput) -> None:
        if self._stop.is_set():
            return
        try:
            while self.q.full():
                self.q.get_nowait()
        except Empty:
            pass
        try:
            self.q.put_nowait(inp)
        except Exception:
            pass

    def latest(self) -> tuple[float, float] | None:
        with self._lock:
            return self._latest

    def latest_geometry(self) -> list[dict] | None:
        with self._lock:
            return self._latest_geometry

    def error(self) -> str | None:
        with self._lock:
            return self._error

    def reset(self) -> None:
        try:
            while True:
                self.q.get_nowait()
        except Empty:
            pass
        with self._lock:
            self._latest = None
            self._latest_geometry = None
            self._error = None
        try:
            self.inner.reset()
        except Exception as e:
            with self._lock:
                self._error = f"reset {type(e).__name__}: {e}"

    def update(self, inp: NavigationInput) -> tuple[float, float] | None:
        """Compatibility path for callers that still expect synchronous updates."""
        self.submit(inp)
        return self.latest()

    def close(self) -> None:
        self._stop.set()
        try:
            self.q.put_nowait(None)  # type: ignore[arg-type]
        except Exception:
            pass
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if hasattr(self.inner, "close"):
            try:
                self.inner.close()
            except Exception:
                pass

    def _inner_geometry(self) -> list[dict] | None:
        for attr in ("latest_geometry", "geometry"):
            fn = getattr(self.inner, attr, None)
            if callable(fn):
                try:
                    return fn()
                except Exception:
                    return None
        return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                inp = self.q.get(timeout=0.1)
            except Empty:
                continue
            if inp is None:
                continue
            try:
                out = self.inner.update(inp)
                if out is not None:
                    with self._lock:
                        self._latest = out
                geometry = self._inner_geometry()
                with self._lock:
                    self._latest_geometry = geometry
            except Exception as e:
                with self._lock:
                    self._error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
