"""Module 1 helpers: scanning/validation, image + video IO, thumbnails, ffmpeg cutting. No models here."""
from __future__ import annotations

import csv
import hashlib
import io
import os
import shutil
import subprocess
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import PHOTO_EXTS, VIDEO_EXTS, THUMB_DIR
from .. import schemas as S

UNSUPPORTED_EXTS = {".heic", ".heif", ".raw", ".cr2", ".nef", ".arw", ".dng"}


class _ByteLRU:
    """Thread-safe bounded in-memory byte cache for thumbnails and video frames."""

    def __init__(self, max_bytes: int = 64 * 1024 * 1024):
        self.max_bytes = max_bytes
        self._items: OrderedDict[tuple, bytes] = OrderedDict()
        self._size = 0
        self._lock = threading.Lock()

    def get(self, key: tuple) -> bytes | None:
        with self._lock:
            val = self._items.get(key)
            if val is not None:
                self._items.move_to_end(key)
            return val

    def put(self, key: tuple, val: bytes) -> None:
        n = len(val)
        if n > self.max_bytes // 4:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._size -= len(old)
            self._items[key] = val
            self._size += n
            while self._size > self.max_bytes and self._items:
                _, evicted = self._items.popitem(last=False)
                self._size -= len(evicted)


_MEM_CACHE = _ByteLRU()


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


def _validate_photo(p: Path) -> str | None:
    try:
        with Image.open(p) as im:
            im.verify()
        return None
    except Exception as e:
        return f"corrupted image ({type(e).__name__})"


def scan_folder_cached(
    root: str | Path,
    scan_cache: dict[str, dict] | None = None,
) -> tuple[list[Path], list[Path], list[S.SkippedFile], dict[str, dict], dict[Path, dict]]:
    """Walk folder, validate files using cached (size, mtime_ns) entries when unchanged, and probe new files in parallel."""
    root = Path(root)
    cache = scan_cache or {}
    new_cache: dict[str, dict] = {}
    candidates: list[tuple[str, Path, str, int, int]] = []

    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if not d.startswith("."))
        for fn in sorted(fns):
            if fn.startswith("."):
                continue
            p = Path(dp) / fn
            ext = p.suffix.lower()
            if ext not in PHOTO_EXTS and ext not in VIDEO_EXTS and ext not in UNSUPPORTED_EXTS:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            rel = p.relative_to(root).as_posix()
            candidates.append((rel, p, ext, int(st.st_size), int(st.st_mtime_ns)))

    results: list[tuple[str, Path, dict] | None] = [None] * len(candidates)
    to_check: list[tuple[int, str, Path, str, int, int]] = []

    for idx, (rel, p, ext, size, mtime_ns) in enumerate(candidates):
        if ext in UNSUPPORTED_EXTS:
            results[idx] = (rel, p, {"kind": "skip", "reason": "unsupported format", "size": size, "mtime_ns": mtime_ns})
            continue
        cached = cache.get(rel)
        if cached and cached.get("size") == size and cached.get("mtime_ns") == mtime_ns:
            results[idx] = (rel, p, cached)
        else:
            to_check.append((idx, rel, p, ext, size, mtime_ns))

    def _check_one(item: tuple[int, str, Path, str, int, int]):
        idx, rel, p, ext, size, mtime_ns = item
        if ext in PHOTO_EXTS:
            err = _validate_photo(p)
            if err:
                return idx, rel, p, {"kind": "skip", "reason": err, "size": size, "mtime_ns": mtime_ns}
            return idx, rel, p, {"kind": "photo", "size": size, "mtime_ns": mtime_ns}
        probe = probe_video(p)
        if probe:
            return idx, rel, p, {"kind": "video", "size": size, "mtime_ns": mtime_ns, "probe": probe}
        return idx, rel, p, {"kind": "skip", "reason": "unreadable video", "size": size, "mtime_ns": mtime_ns}

    if len(to_check) > 1:
        workers = min(8, os.cpu_count() or 4, len(to_check))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, rel, p, entry in pool.map(_check_one, to_check):
                results[idx] = (rel, p, entry)
    elif to_check:
        idx, rel, p, entry = _check_one(to_check[0])
        results[idx] = (rel, p, entry)

    photos: list[Path] = []
    videos: list[Path] = []
    skipped: list[S.SkippedFile] = []
    video_probes: dict[Path, dict] = {}
    for item in results:
        if item is None:
            continue
        rel, p, entry = item
        new_cache[rel] = entry
        k = entry["kind"]
        if k == "photo":
            photos.append(p)
        elif k == "video":
            videos.append(p)
            if "probe" in entry:
                video_probes[p] = entry["probe"]
        else:
            skipped.append(S.SkippedFile(path=str(p), reason=entry["reason"]))
    return photos, videos, skipped, new_cache, video_probes


def scan_folder(root: str | Path) -> tuple[list[Path], list[Path], list[S.SkippedFile]]:
    """Walk the folder, validate every file, skip + report corrupted/unsupported ones."""
    photos, videos, skipped, _, _ = scan_folder_cached(root)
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


def cache_photo_thumb_pil(img: Image.Image, key: str, size: int = 360) -> None:
    """Pre-generate and cache a grid thumbnail from an already-decoded RGB PIL image."""
    cp = THUMB_DIR / f"{key}_{size}.jpg"
    if cp.exists():
        return
    im = img.copy()
    im.thumbnail((size, size))
    data = jpeg_bytes(im, 82)
    tmp = THUMB_DIR / f"{key}_{size}.tmp.jpg"
    tmp.write_bytes(data)
    os.replace(tmp, cp)
    _MEM_CACHE.put(("thumb", key, size), data)


def photo_thumb(path: str | Path, key: str, size: int) -> bytes:
    mk = ("thumb", key, size)
    hit = _MEM_CACHE.get(mk)
    if hit is not None:
        return hit
    cp = THUMB_DIR / f"{key}_{size}.jpg"
    if cp.exists():
        data = cp.read_bytes()
        _MEM_CACHE.put(mk, data)
        return data
    with Image.open(path) as im:
        im.draft("RGB", (size * 2, size * 2))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        data = jpeg_bytes(im, 82)
    tmp = THUMB_DIR / f"{key}_{size}.tmp.jpg"
    tmp.write_bytes(data)
    os.replace(tmp, cp)
    _MEM_CACHE.put(mk, data)
    return data


def frame_at(path: str | Path, t: float, size: int = 360) -> bytes:
    p = Path(path)
    try:
        st = p.stat()
        fhash = hashlib.md5(f"{p}|{st.st_size}|{st.st_mtime_ns}|{t:.2f}|{size}".encode()).hexdigest()[:16]
    except OSError:
        fhash = hashlib.md5(f"{p}|{t:.2f}|{size}".encode()).hexdigest()[:16]
    mk = ("frame", fhash)
    hit = _MEM_CACHE.get(mk)
    if hit is not None:
        return hit
    cp = THUMB_DIR / f"fr_{fhash}.jpg"
    if cp.exists():
        data = cp.read_bytes()
        _MEM_CACHE.put(mk, data)
        return data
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
    data = jpeg_bytes(im, 80)
    tmp = THUMB_DIR / f"fr_{fhash}.tmp.jpg"
    tmp.write_bytes(data)
    os.replace(tmp, cp)
    _MEM_CACHE.put(mk, data)
    return data


def video_thumb(path: str | Path, vid: str, duration: float, size: int) -> bytes:
    mk = ("vthumb", vid, size)
    hit = _MEM_CACHE.get(mk)
    if hit is not None:
        return hit
    cp = THUMB_DIR / f"{vid}_{size}.jpg"
    if cp.exists():
        data = cp.read_bytes()
        _MEM_CACHE.put(mk, data)
        return data
    data = frame_at(path, duration * 0.3, size)
    tmp = THUMB_DIR / f"{vid}_{size}.tmp.jpg"
    tmp.write_bytes(data)
    os.replace(tmp, cp)
    _MEM_CACHE.put(mk, data)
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
