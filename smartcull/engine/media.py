"""Module 1 helpers: scanning/validation, image + video IO, thumbnails, ffmpeg cutting. No models here."""
from __future__ import annotations

import csv
import hashlib
import io
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import PHOTO_EXTS, VIDEO_EXTS, THUMB_DIR
from .. import schemas as S


def file_key(path: Path, root: Path, extra: str = "") -> str:
    st = path.stat()
    rel = path.relative_to(root).as_posix()
    return hashlib.md5(f"{rel}|{st.st_size}|{int(st.st_mtime)}|{extra}".encode()).hexdigest()[:16]


def probe_video(path: str | Path) -> dict | None:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            return None
        return dict(fps=float(fps), frames=n, duration=n / fps,
                    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def scan_folder(root: str | Path) -> tuple[list[Path], list[Path], list[S.SkippedFile]]:
    """Walk the folder, validate every file, skip + report corrupted/unsupported ones."""
    root = Path(root)
    photos, videos, skipped = [], [], []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if not d.startswith("."))
        for fn in sorted(fns):
            p, ext = Path(dp) / fn, Path(fn).suffix.lower()
            if fn.startswith("."):
                continue
            if ext in PHOTO_EXTS:
                try:
                    with Image.open(p) as im:
                        im.verify()
                    photos.append(p)
                except Exception as e:
                    skipped.append(S.SkippedFile(path=str(p), reason=f"corrupted image ({type(e).__name__})"))
            elif ext in VIDEO_EXTS:
                if probe_video(p):
                    videos.append(p)
                else:
                    skipped.append(S.SkippedFile(path=str(p), reason="unreadable video"))
            elif ext in {".heic", ".heif", ".raw", ".cr2", ".nef", ".arw", ".dng"}:
                skipped.append(S.SkippedFile(path=str(p), reason="unsupported format"))
    return photos, videos, skipped


def load_rgb(path: str | Path, max_side: int = 1280):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    W, H = img.size
    s = max_side / max(W, H)
    if s < 1:
        img = img.resize((round(W * s), round(H * s)), Image.LANCZOS)
    return img, W, H


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return np.asarray(img)[:, :, ::-1].copy()


def resize_w(img: np.ndarray, w: int) -> np.ndarray:
    h0, w0 = img.shape[:2]
    return img if w0 <= w else cv2.resize(img, (w, int(h0 * w / w0)))


def jpeg_bytes(img: Image.Image, q: int = 85) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    return buf.getvalue()


def photo_thumb(path: str | Path, key: str, size: int) -> bytes:
    cp = THUMB_DIR / f"{key}_{size}.jpg"
    if cp.exists():
        return cp.read_bytes()
    with Image.open(path) as im:
        im.draft("RGB", (size * 2, size * 2))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        data = jpeg_bytes(im, 82)
    cp.write_bytes(data)
    return data


def frame_at(path: str | Path, t: float, size: int = 360) -> bytes:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        ok, fr = cap.read()
    finally:
        cap.release()
    if not ok:
        fr = np.full((size * 9 // 16, size, 3), 30, np.uint8)
    im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    im.thumbnail((size, size))
    return jpeg_bytes(im, 80)


def video_thumb(path: str | Path, vid: str, duration: float, size: int) -> bytes:
    cp = THUMB_DIR / f"{vid}_{size}.jpg"
    if cp.exists():
        return cp.read_bytes()
    data = frame_at(path, duration * 0.3, size)
    cp.write_bytes(data)
    return data


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg                      # optional fallback
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def cut_clip(src: str | Path, start: float, end: float, out: str | Path, reencode: bool = True) -> None:
    exe = find_ffmpeg()
    if not exe:
        raise RuntimeError("ffmpeg not found - install it and add it to PATH (winget install ffmpeg)")
    cmd = [exe, "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(src), "-t", f"{max(0.1, end - start):.2f}"]
    if reencode:
        cmd += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart"]
    else:
        cmd += ["-c", "copy"]
    cmd.append(str(out))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-300:] or "ffmpeg failed")


def safe_name(s: str, n: int = 60) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)[:n] or "x"


def write_manifest(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list({k: None for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt_t(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
