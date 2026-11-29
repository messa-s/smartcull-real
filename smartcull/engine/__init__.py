from __future__ import annotations

import os

from .base import Engine


def make_engine(dummy: bool | None = None) -> Engine:
    """SMARTCULL_DUMMY=1 -> smartcull/dummy.py (no models, instant, fake data); otherwise the real engine."""
    if dummy is None:
        dummy = os.getenv("SMARTCULL_DUMMY", "0").lower() in ("1", "true", "yes")
    if dummy:
        from ..dummy import DummyEngine
        return DummyEngine()
    from .real import RealEngine
    return RealEngine()
