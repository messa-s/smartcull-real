"""Paths, file types and user-tunable settings (persisted to ~/.smartcull/settings.json)."""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

APP_DIR = Path(os.getenv("SMARTCULL_HOME", Path.home() / ".smartcull"))
CACHE_ROOT = APP_DIR / "cache"
THUMB_DIR = APP_DIR / "thumbs"
for _d in (APP_DIR, CACHE_ROOT, THUMB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}   # HEIC not supported
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

# Thresholds are STARTING POINTS. Flags are derived from raw cached metrics, so changing
# them only triggers a cheap rebuild (no re-analysis).
DEFAULT_TH: dict = dict(
    # photos
    blur_global=60.0, blur_face=40.0,
    dark_mean=60.0, dark_pct=0.45, bright_mean=200.0, bright_pct=0.15,
    low_contrast=35.0, min_side=800,
    ear_closed=0.20, mar_open=0.35, min_face_px=48,
    yaw_max=35.0, pitch_max=30.0,
    dup_sim=0.93, person_sim=0.40,
    # video quality
    v_blur=30.0, v_blur_unusable=10.0, v_black_mean=15.0, v_white_mean=240.0,
    v_shaky=0.012, v_unusable_frac=0.5, v_min_duration=2.0, v_min_segment=2.0, v_dup_sim=0.95,
    # video face / object search filters (applied at search time)
    v_min_face_px=40, v_face_blur_min=25.0, v_face_yaw_max=0.60, v_min_obj_px=48,
)

# Changing these requires re-analysis (they alter what is cached).
DEFAULT_INDEX: dict = dict(
    max_side=1280,              # photo analysis resolution
    video_sample_fps=0.5,       # frames analysed per second of video (0.5 = every 2 seconds)
    video_max_width=1280,
    opt_quality=True,           # quality flags, scores and video segment recommendations
    photo_extra_features=True,  # pose + smile features
    opt_faces=True,             # faces, eyes, pose, smile, face embeddings
    opt_duplicates=True,        # near-duplicate grouping (needs image embeddings)
    opt_text_index=True,        # SigLIP index for text search / moment retrieval
    use_gpu=False,              # use CUDA when available (models are re-created when this changes)
    yolo_model="yolov8n.pt",
    yolo_pose_model="yolov8n-pose.pt",
)


@dataclass
class Settings:
    th: dict = field(default_factory=lambda: dict(DEFAULT_TH))
    index: dict = field(default_factory=lambda: dict(DEFAULT_INDEX))
    path: Path = APP_DIR / "settings.json"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        if s.path.exists():
            try:
                raw = json.loads(s.path.read_text())
                s.th.update({k: v for k, v in raw.get("th", {}).items() if k in DEFAULT_TH})
                s.index.update({k: v for k, v in raw.get("index", {}).items() if k in DEFAULT_INDEX})
            except Exception:
                pass
        return s

    def save(self) -> None:
        with self._lock:
            self.path.write_text(json.dumps(dict(th=self.th, index=self.index), indent=2))

    def update(self, th: dict | None = None, index: dict | None = None) -> bool:
        """Returns True if an index-affecting value changed (re-analysis needed)."""
        changed = False
        for k, v in (th or {}).items():
            if k in DEFAULT_TH:
                self.th[k] = type(DEFAULT_TH[k])(v)
        for k, v in (index or {}).items():
            if k in DEFAULT_INDEX:
                t = type(DEFAULT_INDEX[k])
                v = (str(v).lower() in ("1", "true", "yes")) if t is bool else t(v)
                changed |= self.index[k] != v
                self.index[k] = v
        self.save()
        return changed

    def reset(self) -> None:
        self.th, self.index = dict(DEFAULT_TH), dict(DEFAULT_INDEX)
        self.save()

    def index_signature(self) -> str:
        return "|".join(f"{k}={self.index[k]}" for k in sorted(self.index) if k != "use_gpu")

    def as_dict(self) -> dict:
        return dict(th=dict(self.th), index=dict(self.index))


SETTINGS = Settings.load()
