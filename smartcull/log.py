"""Terminal logging. Level via SMARTCULL_LOG_LEVEL (DEBUG, INFO, WARNING; default INFO); colours via NO_COLOR / FORCE_COLOR."""
from __future__ import annotations

import functools
import logging
import os
import sys
import time

_COL = {"DEBUG": "\033[90m", "INFO": "\033[36m", "WARNING": "\033[33m", "ERROR": "\033[31m", "CRITICAL": "\033[35;1m"}


class _Fmt(logging.Formatter):
    def __init__(self, color: bool):
        super().__init__("%(asctime)s %(levelname)-7s %(name)-18s %(message)s", "%H:%M:%S")
        self.color = color

    def format(self, record):
        s = super().format(record)
        return f"{_COL.get(record.levelname, '')}{s}\033[0m" if self.color else s


def setup(level: str | None = None) -> logging.Logger:
    """Idempotent; safe to call from run.py, create_app() and tests."""
    root = logging.getLogger("smartcull")
    level = (level or os.getenv("SMARTCULL_LOG_LEVEL", "INFO")).upper()
    root.setLevel(getattr(logging, level, logging.INFO))
    if not any(getattr(h, "_smartcull", False) for h in root.handlers):
        h = logging.StreamHandler(sys.stderr)
        h._smartcull = True                                    # type: ignore[attr-defined]
        h.setFormatter(_Fmt((sys.stderr.isatty() and not os.getenv("NO_COLOR")) or bool(os.getenv("FORCE_COLOR"))))
        root.addHandler(h)
        root.propagate = False
        for noisy in ("httpx", "httpcore", "urllib3", "PIL", "matplotlib", "multipart"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    return root


def get(name: str) -> logging.Logger:
    return logging.getLogger(f"smartcull.{name}")


class loading:
    """with loading('InsightFace'): ...   ->  'Loading InsightFace…' / 'InsightFace ready (3.2s)'."""

    def __init__(self, what: str):
        self.what, self.log = what, get("models")

    def __enter__(self):
        self.t = time.perf_counter()
        self.log.info("Loading %s…", self.what)
        return self

    def __exit__(self, et, ev, tb):
        if et:
            self.log.error("Failed to load %s: %s", self.what, ev)
        else:
            self.log.info("%s ready (%.1fs)", self.what, time.perf_counter() - self.t)


def timed(label: str, logger: str = "engine"):
    """Decorator: logs how long a call took (INFO), and any exception it raised (WARNING, no traceback - the API layer handles those)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrap(*a, **k):
            t = time.perf_counter()
            try:
                r = fn(*a, **k)
            except Exception as e:
                get(logger).warning("%s failed after %.2fs: %s", label, time.perf_counter() - t, e)
                raise
            n = len(r) if hasattr(r, "__len__") else None
            get(logger).info("%s done in %.2fs%s", label, time.perf_counter() - t, f" ({n} results)" if n is not None else "")
            return r
        return wrap
    return deco
