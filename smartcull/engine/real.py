"""RealEngine: wires Module 1 (import) + Module 2 (models/processing) + the in-memory libraries."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
        self._item_cache: dict[tuple[str, str], tuple[dict, dict]] = {}
        self.generation: int = 0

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
        store = Store(root, self.name)
        scan_cache = store.load_scan_cache()
        photos, videos, skipped, new_cache, video_probes = media.scan_folder_cached(root, scan_cache)
        if new_cache != scan_cache:
            store.save_scan_cache(new_cache)
        log.info("Scanned %s in %.1fs: %d photos, %d videos", root, time.perf_counter() - t0, len(photos), len(videos))
        sig = SETTINGS.index_signature()
        with self.lock:
            if self.root != root:
                self._item_cache.clear()
            self.root = root
            self.store = store
            self.photo_files = {media.file_key(p, root, sig): p for p in photos}
            self.video_files = {media.file_key(p, root, sig): p for p in videos}
            self.video_dur = {
                k: (video_probes.get(p) or media.probe_video(p) or {}).get("duration", 0.0)
                for k, p in self.video_files.items()
            }
            self.photos = self.videos = None
            self.generation += 1
        if any(self.store.has("photos", k) for k in self.photo_files) or any(self.store.has("videos", k) for k in self.video_files):
            log.info("Found cached analysis for this folder - rebuilding libraries from cache")
            self.rebuild()                                  # previously analysed: show results immediately
        return S.OpenResult(folder=str(root), photos=len(photos), videos=len(videos), skipped=skipped)

    def analyze(self, progress, cancelled) -> dict:
        if not self.store:
            raise NotReady("Open a folder first.")
        self._rekey()                                       # analysis options may have changed the cache signature
        todo_photos = [("photos", k, p) for k, p in self.photo_files.items() if not self.store.has("photos", k)]
        todo_videos = [("videos", k, p) for k, p in self.video_files.items() if not self.store.has("videos", k)]
        total_todo = len(todo_photos) + len(todo_videos)
        failed = []
        log.info("Analysis: %d new file(s) (%d photos, %d videos); %d already cached. Options: faces=%s duplicates=%s text_index=%s sample_fps=%s gpu=%s",
                 total_todo, len(todo_photos), len(todo_videos), len(self.photo_files) + len(self.video_files) - total_todo,
                 SETTINGS.index["opt_faces"], SETTINGS.index["opt_duplicates"], SETTINGS.index["opt_text_index"],
                 SETTINGS.index["video_sample_fps"], SETTINGS.index["use_gpu"])
        progress(0, total_todo, f"{total_todo} new files to analyse")
        t_all = time.perf_counter()
        done_count = 0
        want_emb = bool(SETTINGS.index.get("opt_duplicates", True) or SETTINGS.index.get("opt_text_index", True))
        max_side = int(SETTINGS.index["max_side"])

        def _decode_photo(item):
            _, k, p = item
            loaded = media.load_rgb(p, max_side)
            try:
                media.cache_photo_thumb_pil(loaded[0], k, 360)
            except Exception:
                pass
            return loaded

        save_futures = []
        with ThreadPoolExecutor(max_workers=2) as save_pool, ThreadPoolExecutor(max_workers=4) as io_pool:
            # Process photos in small batches for pipelined I/O + batched SigLIP embedding
            BATCH = 8
            for b0 in range(0, len(todo_photos), BATCH):
                if cancelled():
                    log.warning("Analysis cancelled after %d/%d files", done_count, total_todo)
                    break
                chunk = todo_photos[b0:b0 + BATCH]
                decoded: list[tuple[str, Path, tuple | None, Exception | None]] = []
                for item, fut in zip(chunk, [io_pool.submit(_decode_photo, it) for it in chunk]):
                    _, k, p = item
                    try:
                        decoded.append((k, p, fut.result(), None))
                    except Exception as e:
                        decoded.append((k, p, None, e))

                ok_imgs = [d[2][0] for d in decoded if d[2] is not None]
                batch_embs = self.M.embed_images(ok_imgs, bs=len(ok_imgs)) if (want_emb and ok_imgs) else None
                emb_idx = 0

                for k, p, preloaded, err in decoded:
                    if cancelled():
                        log.warning("Analysis cancelled after %d/%d files", done_count, total_todo)
                        break
                    t_one = time.perf_counter()
                    if err is not None:
                        failed.append(f"{p.name}: {err}")
                        log.warning("Failed to analyse %s: %s", p, err, exc_info=log.isEnabledFor(10))
                    else:
                        img_emb = None
                        if batch_embs is not None:
                            img_emb = batch_embs[emb_idx]
                            emb_idx += 1
                        try:
                            meta, arrays = analyze_photo(p, self.M, SETTINGS.index, SETTINGS.th,
                                                         preloaded=preloaded, img_emb=img_emb)
                            self._item_cache[("photos", k)] = (meta, arrays)
                            save_futures.append(save_pool.submit(self.store.save, "photos", k, meta, arrays))
                        except Exception as e:
                            failed.append(f"{p.name}: {e}")
                            log.warning("Failed to analyse %s: %s", p, e, exc_info=log.isEnabledFor(10))
                        else:
                            log.debug("Analysed photo %s in %.2fs", p.name, time.perf_counter() - t_one)
                    done_count += 1
                    progress(done_count, total_todo, p.name)
                    if done_count % 25 == 0 or done_count == total_todo:
                        el = time.perf_counter() - t_all
                        log.info("Analysed %d/%d files (%.1f files/s, elapsed %.0fs)", done_count, total_todo, done_count / max(el, 1e-6), el)

            for _, k, p in todo_videos:
                if cancelled():
                    log.warning("Analysis cancelled after %d/%d files", done_count, total_todo)
                    break
                t_one = time.perf_counter()
                try:
                    meta, arrays = analyze_video(p, self.M, SETTINGS.index, cancelled=cancelled)
                    self._item_cache[("videos", k)] = (meta, arrays)
                    save_futures.append(save_pool.submit(self.store.save, "videos", k, meta, arrays))
                except Exception as e:
                    failed.append(f"{p.name}: {e}")
                    log.warning("Failed to analyse %s: %s", p, e, exc_info=log.isEnabledFor(10))
                else:
                    log.debug("Analysed video %s in %.2fs", p.name, time.perf_counter() - t_one)
                done_count += 1
                progress(done_count, total_todo, p.name)
                if done_count % 25 == 0 or done_count == total_todo:
                    el = time.perf_counter() - t_all
                    log.info("Analysed %d/%d files (%.1f files/s, elapsed %.0fs)", done_count, total_todo, done_count / max(el, 1e-6), el)

            for fut in save_futures:
                fut.result()

        progress(total_todo, total_todo, "building indexes")
        self.rebuild()
        log.info("Analysis finished in %.1fs: %d ok, %d failed", time.perf_counter() - t_all, done_count - len(failed), len(failed))
        return dict(analyzed=done_count - len(failed), failed=failed)

    def _rekey(self) -> None:
        sig = SETTINGS.index_signature()
        with self.lock:
            self.photo_files = {media.file_key(p, self.root, sig): p for p in self.photo_files.values()}
            durs = {p: d for k, d in self.video_dur.items() for p in [self.video_files[k]]} if self.video_files else {}
            self.video_files = {media.file_key(p, self.root, sig): p for p in self.video_files.values()}
            self.video_dur = {k: durs.get(p, 0.0) for k, p in self.video_files.items()}

    def _load_cached(self, kind: str, keys: dict[str, Path]) -> dict[str, tuple[dict, dict]]:
        out: dict[str, tuple[dict, dict]] = {}
        to_load: list[str] = []
        for k in keys:
            ck = (kind, k)
            if ck in self._item_cache:
                out[k] = self._item_cache[ck]
            elif self.store.has(kind, k):
                to_load.append(k)
        if len(to_load) > 1:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for k, item in zip(to_load, pool.map(lambda key: self.store.load(kind, key), to_load)):
                    self._item_cache[(kind, k)] = item
                    out[k] = item
        elif to_load:
            k = to_load[0]
            item = self.store.load(kind, k)
            self._item_cache[(kind, k)] = item
            out[k] = item
        return out

    def rebuild(self) -> None:
        if not self.store:
            return
        t0 = time.perf_counter()
        with self.lock:
            ph = self._load_cached("photos", self.photo_files)
            vi = self._load_cached("videos", self.video_files)
            if ph:
                lib = PhotoLibrary(self.M, SETTINGS.th)
                lib.build(ph, SETTINGS.th)
                self.photos = lib
            else:
                self.photos = None
            if vi:
                lib = VideoLibrary(self.M, SETTINGS.th)
                lib.build(vi, SETTINGS.th)
                self.videos = lib
            else:
                self.videos = None
            self.generation += 1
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
