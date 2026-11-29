"""RealEngine: wires Module 1 (import) + Module 2 (models/processing) + the in-memory libraries."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import schemas as S
from ..config import SETTINGS
from ..log import get as _get, timed
from . import media
from .base import Engine
from .export import run_export
from .models import Models
from .photos import PhotoLibrary, analyze_photo
from .refs import ref_crop, ref_objects
from .store import Store
from .videos import VideoLibrary, analyze_video


log = _get("engine")


class NotReady(RuntimeError):
    pass


class RealEngine(Engine):
    name = "real"

    def __init__(self, models: Models | None = None):
        self._M = models
        self._injected = models is not None          # tests inject fake models
        self.lock = threading.RLock()
        self.root: Path | None = None
        self.store: Store | None = None
        self.photo_files: dict[str, Path] = {}
        self.video_files: dict[str, Path] = {}
        self.video_dur: dict[str, float] = {}
        self.photos: PhotoLibrary | None = None
        self.videos: VideoLibrary | None = None

    @property
    def M(self) -> Models:
        if not self._injected:
            want = bool(SETTINGS.index.get("use_gpu", False))
            if self._M is None or getattr(self._M, "use_gpu", None) != want:
                self._M = Models(use_gpu=want)
        return self._M

    # ---------------------------------------------------------------- library
    def open_folder(self, folder: str) -> S.OpenResult:
        root = Path(folder).expanduser()
        if not root.is_dir():
            raise ValueError(f"Not a folder: {folder}")
        t0 = time.perf_counter()
        photos, videos, skipped = media.scan_folder(root)
        log.info("Scanned %s in %.1fs: %d photos, %d videos", root, time.perf_counter() - t0, len(photos), len(videos))
        sig = SETTINGS.index_signature()
        with self.lock:
            self.root = root
            self.store = Store(root, self.name)
            self.photo_files = {media.file_key(p, root, sig): p for p in photos}
            self.video_files = {media.file_key(p, root, sig): p for p in videos}
            self.video_dur = {k: (media.probe_video(p) or {}).get("duration", 0.0) for k, p in self.video_files.items()}
            self.photos = self.videos = None
        if any(self.store.has("photos", k) for k in self.photo_files) or any(self.store.has("videos", k) for k in self.video_files):
            log.info("Found cached analysis for this folder - rebuilding libraries from cache")
            self.rebuild()                                  # previously analysed: show results immediately
        return S.OpenResult(folder=str(root), photos=len(photos), videos=len(videos), skipped=skipped)

    def analyze(self, progress, cancelled) -> dict:
        if not self.store:
            raise NotReady("Open a folder first.")
        self._rekey()                                       # analysis options may have changed the cache signature
        todo = [("photos", k, p) for k, p in self.photo_files.items() if not self.store.has("photos", k)] + \
               [("videos", k, p) for k, p in self.video_files.items() if not self.store.has("videos", k)]
        failed = []
        n_ph = sum(t[0] == "photos" for t in todo)
        log.info("Analysis: %d new file(s) (%d photos, %d videos); %d already cached. Options: faces=%s duplicates=%s text_index=%s sample_fps=%s gpu=%s",
                 len(todo), n_ph, len(todo) - n_ph, len(self.photo_files) + len(self.video_files) - len(todo),
                 SETTINGS.index["opt_faces"], SETTINGS.index["opt_duplicates"], SETTINGS.index["opt_text_index"],
                 SETTINGS.index["video_sample_fps"], SETTINGS.index["use_gpu"])
        progress(0, len(todo), f"{len(todo)} new files to analyse")
        t_all = time.perf_counter()
        for i, (kind, k, p) in enumerate(todo):
            if cancelled():
                log.warning("Analysis cancelled after %d/%d files", i, len(todo))
                break
            t_one = time.perf_counter()
            try:
                if kind == "photos":
                    meta, arrays = analyze_photo(p, self.M, SETTINGS.index, SETTINGS.th)
                else:
                    meta, arrays = analyze_video(p, self.M, SETTINGS.index, cancelled=cancelled)
                self.store.save(kind, k, meta, arrays)
            except Exception as e:                           # corrupted/odd file: skip, report, carry on
                failed.append(f"{p.name}: {e}")
                log.warning("Failed to analyse %s: %s", p, e, exc_info=log.isEnabledFor(10))
            else:
                log.debug("Analysed %s %s in %.2fs", kind[:-1], p.name, time.perf_counter() - t_one)
            progress(i + 1, len(todo), p.name)
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                el = time.perf_counter() - t_all
                log.info("Analysed %d/%d files (%.1f files/s, elapsed %.0fs)", i + 1, len(todo), (i + 1) / max(el, 1e-6), el)
        progress(len(todo), len(todo), "building indexes")
        self.rebuild()
        log.info("Analysis finished in %.1fs: %d ok, %d failed", time.perf_counter() - t_all, len(todo) - len(failed), len(failed))
        return dict(analyzed=len(todo) - len(failed), failed=failed)

    def _rekey(self) -> None:
        sig = SETTINGS.index_signature()
        with self.lock:
            self.photo_files = {media.file_key(p, self.root, sig): p for p in self.photo_files.values()}
            durs = {p: d for k, d in self.video_dur.items() for p in [self.video_files[k]]} if self.video_files else {}
            self.video_files = {media.file_key(p, self.root, sig): p for p in self.video_files.values()}
            self.video_dur = {k: durs.get(p, 0.0) for k, p in self.video_files.items()}

    def rebuild(self) -> None:
        if not self.store:
            return
        t0 = time.perf_counter()
        with self.lock:
            ph = {k: self.store.load("photos", k) for k in self.photo_files if self.store.has("photos", k)}
            vi = {k: self.store.load("videos", k) for k in self.video_files if self.store.has("videos", k)}
            if ph:
                lib = PhotoLibrary(self.M, SETTINGS.th)
                lib.build(ph, SETTINGS.th)
                self.photos = lib
            if vi:
                lib = VideoLibrary(self.M, SETTINGS.th)
                lib.build(vi, SETTINGS.th)
                self.videos = lib
        log.info("Libraries built in %.1fs: %d photos (%d duplicate groups), %d videos (%d similar groups)", time.perf_counter() - t0,
                 len(self.photos.rows) if self.photos else 0, self.photos.n_dup_groups if self.photos else 0,
                 len(self.videos.rows) if self.videos else 0, self.videos.n_dup_groups if self.videos else 0)

    def summary(self) -> S.Summary:
        s = S.Summary(folder=str(self.root) if self.root else None, photos=len(self.photo_files),
                      videos=len(self.video_files), backend=self.name)
        if self.photos:
            s.analyzed_photos, s.photo_dup_groups = len(self.photos.rows), self.photos.n_dup_groups
            for r in self.photos.rows:
                for f in r["flags"]:
                    s.photo_flags[f] = s.photo_flags.get(f, 0) + 1
        if self.videos:
            s.analyzed_videos, s.video_dup_groups = len(self.videos.rows), self.videos.n_dup_groups
            for r in self.videos.rows:
                for f in r["flags"]:
                    s.video_flags[f] = s.video_flags.get(f, 0) + 1
        return s

    # ---------------------------------------------------------------- media
    def thumb(self, key: str, size: int) -> bytes:
        if key in self.photo_files:
            return media.photo_thumb(self.photo_files[key], key, size)
        if key in self.video_files:
            return media.video_thumb(self.video_files[key], key, self.video_dur.get(key, 0.0), size)
        raise KeyError(key)

    def frame(self, video_id: str, t: float, size: int) -> bytes:
        return media.frame_at(self.video_files[video_id], t, size)

    def media_path(self, item_id: str) -> Path:
        return self.photo_files.get(item_id) or self.video_files[item_id]

    # ---------------------------------------------------------------- photos
    def _p(self) -> PhotoLibrary:
        if not self.photos:
            raise NotReady("No analysed photos yet - run Analyze first.")
        return self.photos

    def _v(self) -> VideoLibrary:
        if not self.videos:
            raise NotReady("No analysed videos yet - run Analyze first.")
        return self.videos

    def list_photos(self, f):
        rows = self._p().select(f)
        return S.PhotoListResponse(total=len(rows), items=[PhotoLibrary.item(r) for r in rows[: f.limit]])

    def photo_detail(self, key):
        return self._p().detail(key)

    @timed("Photo text search")
    def search_photos_text(self, r):
        return self._p().search_text(r.query, r.top_k, r.filter)

    @timed("Photo person search")
    def search_photos_person(self, r):
        return self._p().search_person(r.ref_path, r.thr, r.top_k, r.filter)

    @timed("Photo object search")
    def search_photos_object(self, r):
        return self._p().search_object(r.ref_path, r.object_index, r.crop_box, r.top_k, r.filter)

    @timed("Photo pose search")
    def search_photos_pose(self, r):
        return self._p().search_pose(r.ref_path, r.mirror, r.top_k, r.filter)

    @timed("Photo smile search")
    def search_photos_smile(self, r):
        return self._p().search_smile(r.ref_path, r.thr, r.max_yaw, r.top_k, r.filter)

    # ---------------------------------------------------------------- videos
    def list_videos(self, f):
        rows = self._v().select(f)
        return S.VideoListResponse(total=len(rows), items=[VideoLibrary.item(r) for r in rows[: f.limit]])

    def video_detail(self, video_id):
        return self._v().detail(video_id)

    @timed("Video moment search")
    def search_videos_moment(self, r):
        return self._v().search_moment(r)

    @timed("Video person search")
    def search_videos_person(self, r):
        return self._v().search_person(r)

    @timed("Video together search")
    def search_videos_together(self, r):
        return self._v().search_together(r)

    @timed("Video object search")
    def search_videos_object(self, r):
        return self._v().search_object(r)

    def noise_floor(self):
        return self._v().noise_floor()

    # ---------------------------------------------------------------- reference helpers
    def query_objects(self, ref_path):
        _, objs = ref_objects(ref_path, self.M)
        return [S.QueryObject(index=i, name=o.name, bbox=list(o.bbox)) for i, o in enumerate(objs)]

    def query_object_crop(self, ref_path, index):
        crop, _ = ref_crop(ref_path, self.M, index)
        return media.jpeg_bytes(Image.fromarray(crop[:, :, ::-1]))

    # ---------------------------------------------------------------- export
    def export(self, r, progress, cancelled):
        def rp(key):
            return self.photo_files.get(key)

        def rv(vid):
            p = self.video_files.get(vid)
            return (p, p.name) if p else None
        return run_export(r, rp, rv, self.root, progress, cancelled)
