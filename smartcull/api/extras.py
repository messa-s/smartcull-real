"""Browser-support endpoints: server-side folder picker, drag-and-drop upload, reference-photo upload,
recent folders, preferences, and 'open folder in file manager'."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile

from .. import log as _log
from ..config import APP_DIR, PHOTO_EXTS, VIDEO_EXTS

log = _log.get("upload")

IMPORTS, REFS = APP_DIR / "imports", APP_DIR / "refs"
RECENT_F, PREFS_F = APP_DIR / "recent.json", APP_DIR / "prefs.json"
for _d in (IMPORTS, REFS):
    _d.mkdir(exist_ok=True)


def _load(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def record_recent(path: str, photos: int, videos: int) -> None:
    items = [x for x in _load(RECENT_F, []) if x["path"] != path]
    items.insert(0, dict(path=path, name=Path(path).name or path, photos=photos, videos=videos, ts=int(time.time())))
    RECENT_F.write_text(json.dumps(items[:8]))


def _count(d: Path) -> tuple[int, int]:
    p = v = 0
    try:
        with os.scandir(d) as it:
            for n, e in enumerate(it):
                if n > 3000:
                    break
                ext = os.path.splitext(e.name)[1].lower()
                p += ext in PHOTO_EXTS
                v += ext in VIDEO_EXTS
    except OSError:
        pass
    return p, v


def _shortcuts() -> list[dict]:
    home = Path.home()
    out = [dict(name="Home", path=str(home))]
    for n in ("Desktop", "Pictures", "Videos", "Downloads", "Documents"):
        if (home / n).is_dir():
            out.append(dict(name=n, path=str(home / n)))
    roots = [Path("/media"), Path("/run/media") / os.environ.get("USER", ""), Path("/mnt")] if os.name != "nt" else \
            [Path(f"{c}:/") for c in "CDEFGHIJ" if Path(f"{c}:/").exists()]
    for r in roots:
        if r.is_dir():
            subs = [x for x in sorted(r.iterdir()) if x.is_dir()] if os.name != "nt" else [r]
            out += [dict(name=x.name or str(x), path=str(x)) for x in subs[:6]]
    return out


def register(app: FastAPI) -> None:
    @app.get("/api/fs/list")
    def fs_list(path: str = "", hidden: bool = False):
        p = Path(path).expanduser() if path else Path.home()
        while not p.is_dir() and p != p.parent:
            p = p.parent
        dirs = []
        try:
            for e in sorted(os.scandir(p), key=lambda e: e.name.casefold()):
                if e.is_dir(follow_symlinks=False) and (hidden or not e.name.startswith(".")):
                    ph, vi = _count(Path(e.path))
                    dirs.append(dict(name=e.name, path=e.path, photos=ph, videos=vi))
        except PermissionError:
            pass
        ph, vi = _count(p)
        return dict(path=str(p), parent=str(p.parent) if p.parent != p else None, dirs=dirs, photos=ph, videos=vi, shortcuts=_shortcuts())

    @app.post("/api/fs/mkdir")
    def fs_mkdir(body: dict):
        p = Path(body["path"]).expanduser() / body["name"].strip().replace("/", "_").replace("\\", "_")
        p.mkdir(parents=True, exist_ok=True)
        return dict(path=str(p))

    @app.post("/api/library/upload")
    def upload(session: str = Form(...), files: list[UploadFile] = File(...), paths: list[str] = Form(...)):
        """Drag-and-drop: browsers cannot expose real folder paths, so dropped files are COPIED into
        ~/.smartcull/imports/<session>. (Use 'Open folder...' to analyse a folder in place.)"""
        base = IMPORTS / "".join(c if c.isalnum() or c in "-_ ." else "_" for c in session)[:80]
        saved = skipped = 0
        for f, rel in zip(files, paths):
            parts = [x for x in Path(rel.replace("\\", "/")).parts if x not in ("", ".", "..", "/") and ":" not in x]
            if not parts or Path(parts[-1]).suffix.lower() not in PHOTO_EXTS | VIDEO_EXTS:
                skipped += 1
                continue
            dest = base.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out)
            saved += 1
        log.info("Upload into %s: %d saved, %d skipped", base, saved, skipped)
        return dict(dir=str(base), saved=saved, skipped=skipped)

    @app.post("/api/refs/upload")
    def ref_upload(file: UploadFile = File(...)):
        data = file.file.read()
        ext = Path(file.filename or "x.jpg").suffix.lower()
        if ext not in PHOTO_EXTS:
            raise ValueError("Reference must be an image (jpg, png, webp, bmp, tif).")
        dest = REFS / f"{hashlib.md5(data).hexdigest()[:12]}{ext}"
        dest.write_bytes(data)
        log.info("Reference photo stored: %s", dest)
        return dict(path=str(dest))

    @app.get("/api/recent")
    def recent():
        return [x for x in _load(RECENT_F, []) if Path(x["path"]).is_dir()]

    @app.get("/api/prefs")
    def get_prefs():
        return _load(PREFS_F, {})

    @app.put("/api/prefs")
    def put_prefs(body: dict):
        d = _load(PREFS_F, {})
        d.update(body)
        PREFS_F.write_text(json.dumps(d))
        return d

    @app.post("/api/open-path")
    def open_path(body: dict):
        p = Path(body["path"])
        if not p.exists():
            raise FileNotFoundError(str(p))
        if sys.platform.startswith("win"):
            os.startfile(str(p))                                   # type: ignore[attr-defined]
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True}
