"""Per-item on-disk cache (meta json + numpy arrays in one .npz). Incremental and crash-safe."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..config import CACHE_ROOT


class Store:
    def __init__(self, root: Path, backend: str):
        h = hashlib.md5(str(Path(root).resolve()).encode()).hexdigest()[:12]
        self.dir = CACHE_ROOT / h / backend
        for k in ("photos", "videos"):
            (self.dir / k).mkdir(parents=True, exist_ok=True)

    def _p(self, kind: str, key: str) -> Path:
        return self.dir / kind / f"{key}.npz"

    def has(self, kind: str, key: str) -> bool:
        return self._p(kind, key).exists()

    def save(self, kind: str, key: str, meta: dict, arrays: dict) -> None:
        tmp = self.dir / kind / f"{key}.tmp.npz"
        np.savez_compressed(tmp, __meta=np.array(json.dumps(meta)), **arrays)
        os.replace(tmp, self._p(kind, key))

    def load(self, kind: str, key: str) -> tuple[dict, dict]:
        with np.load(self._p(kind, key), allow_pickle=False) as z:
            meta = json.loads(str(z["__meta"]))
            arrays = {k: z[k] for k in z.files if k != "__meta"}
        return meta, arrays
