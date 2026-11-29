"""Module 4 export: COPY selected photos / whole videos and CUT clips into organised folders.
Originals are never modified or deleted."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

from .. import log as _log
from .. import schemas as S
from .media import cut_clip, safe_name, write_manifest


log = _log.get("export")


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _unique(dest: Path) -> Path:
    if not dest.exists():
        return dest
    i = 1
    while True:
        cand = dest.with_name(f"{dest.stem}_{i}{dest.suffix}")
        if not cand.exists():
            return cand
        i += 1


def run_export(r: S.ExportReq, resolve_photo: Callable[[str], Path | None],
               resolve_video: Callable[[str], tuple[Path, str] | None],
               source_root: Path | None, progress, cancelled) -> S.ExportResult:
    if not r.out_dir.strip():
        raise ValueError("Choose an export folder.")
    out = Path(r.out_dir).expanduser()
    if source_root is not None and _inside(out, source_root):
        raise ValueError("Export folder must be outside the media folder (originals are never touched).")
    base = out / safe_name(r.subfolder) if r.subfolder else out
    total = len(r.photos) + len(r.clips) + len(r.videos)
    res, manifest, done = S.ExportResult(out_dir=str(base)), [], 0
    if total == 0:
        raise ValueError("Nothing selected to export.")
    base.mkdir(parents=True, exist_ok=True)
    log.info("Export to %s: %d photos, %d clips, %d videos (re-encode=%s)", base, len(r.photos), len(r.clips), len(r.videos), r.reencode)

    def step(msg):
        nonlocal done
        done += 1
        progress(done, total, msg)

    if r.photos:
        (base / "photos").mkdir(exist_ok=True)
    for key in r.photos:
        if cancelled():
            break
        src = resolve_photo(key)
        if not src or not src.exists():
            res.failed.append(f"photo {key}: not found")
            step("skipped")
            continue
        dest = _unique(base / "photos" / src.name)
        shutil.copy2(src, dest)
        manifest.append(dict(type="photo", output=str(dest), source=str(src)))
        res.photos += 1
        step(src.name)

    if r.clips:
        (base / "clips").mkdir(exist_ok=True)
    for i, c in enumerate(r.clips, 1):
        if cancelled():
            break
        v = resolve_video(c.video_id)
        if not v:
            res.failed.append(f"clip {c.video_id}: video not found")
            step("skipped")
            continue
        src, name = v
        label = f"_{safe_name(c.label, 24)}" if c.label else ""
        dest = _unique(base / "clips" / f"{Path(name).stem}{label}_{c.start:.1f}-{c.end:.1f}s.mp4")
        try:
            cut_clip(src, c.start, c.end, dest, r.reencode)
            manifest.append(dict(type="clip", output=str(dest), source=str(src), start=c.start, end=c.end))
            res.clips += 1
        except Exception as e:
            res.failed.append(f"clip {name} {c.start:.1f}-{c.end:.1f}: {e}")
            log.warning("Clip cut failed for %s %.1f-%.1f: %s", name, c.start, c.end, e)
        step(f"{name} {c.start:.1f}s")

    if r.videos:
        (base / "videos").mkdir(exist_ok=True)
    for vid in r.videos:
        if cancelled():
            break
        v = resolve_video(vid)
        if not v:
            res.failed.append(f"video {vid}: not found")
            step("skipped")
            continue
        src, name = v
        dest = _unique(base / "videos" / name)
        shutil.copy2(src, dest)
        manifest.append(dict(type="video", output=str(dest), source=str(src)))
        res.videos += 1
        step(name)

    for f in res.failed:
        log.warning("Export problem: %s", f)
    log.info("Export finished: %d photos, %d clips, %d videos, %d failed", res.photos, res.clips, res.videos, len(res.failed))
    if r.write_manifest and manifest:
        mp = base / "manifest.csv"
        write_manifest(mp, manifest)
        res.manifest = str(mp)
    return res
