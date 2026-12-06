"""Placeholder engine for fast front-end iteration (same API/contract as the real engine, no models).

Run the app with   SMARTCULL_DUMMY=1   (PowerShell:  $env:SMARTCULL_DUMMY=1; python run.py)
It fabricates a synthetic library (jpg photos + short mp4 clips under ~/.smartcull/dummy_media), pretends to
analyse it, and returns plausible-looking filters / searches / clips so every screen can be built and tested.
Edit freely - nothing else depends on the fake data. Real engine: smartcull/engine/real.py.
"""
from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import schemas as S
from .config import APP_DIR
from .engine import media
from .engine.base import Engine
from .engine.export import run_export
from .engine.photos import PhotoLibrary
from .engine.videos import VideoLibrary

N_PHOTOS, N_VIDEOS = 60, 6
MEDIA = APP_DIR / "dummy_media"
PALETTE = [(220, 70, 70), (70, 160, 220), (90, 190, 110), (230, 190, 60), (160, 100, 210), (240, 140, 80)]
OBJECTS = ["dog", "bottle", "backpack", "laptop", "chair", "car", "bicycle"]


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16))


def _make_photo(path: Path, i: int) -> None:
    r = _rng("photo", i)
    c = PALETTE[i % len(PALETTE)]
    im = Image.new("RGB", (640, 400), c)
    d = ImageDraw.Draw(im)
    for y in range(400):
        d.line([(0, y), (640, y)], fill=tuple(int(v * (0.5 + 0.5 * y / 400)) for v in c))
    for _ in range(r.randint(1, 4)):
        x, y, s = r.randint(60, 580), r.randint(60, 340), r.randint(30, 80)
        d.ellipse([x - s, y - s, x + s, y + s], fill=(250, 235, 215), outline=(40, 40, 40), width=3)
        d.ellipse([x - s // 3, y - s // 4, x - s // 6, y - s // 8], fill=(30, 30, 30))
        d.ellipse([x + s // 6, y - s // 4, x + s // 3, y - s // 8], fill=(30, 30, 30))
    d.text((12, 10), f"dummy photo {i:03d}", fill=(255, 255, 255))
    im.save(path, quality=88)


def _make_video(path: Path, i: int) -> float:
    fps, secs, W, H = 12, 8 + 2 * (i % 3), 320, 180
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not vw.isOpened():
        return float(secs)
    c = PALETTE[i % len(PALETTE)][::-1]
    for f in range(fps * secs):
        fr = np.full((H, W, 3), c, np.uint8)
        x = int((f / (fps * secs)) * (W - 60)) + 30
        cv2.circle(fr, (x, 90 + int(30 * np.sin(f / 6))), 24, (245, 240, 230), -1)
        cv2.putText(fr, f"dummy clip {i}  {f / fps:4.1f}s", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        vw.write(fr)
    vw.release()
    return float(secs)


class DummyEngine(Engine):
    name = "dummy"

    def __init__(self):
        self.root: Path | None = None
        self.photo_paths: dict[str, Path] = {}
        self.video_paths: dict[str, Path] = {}
        self.photos: PhotoLibrary | None = None
        self.videos: VideoLibrary | None = None
        self.analyzed = False
        self.folder = ""
        self.generation = 0

    # ---------------------------------------------------------------- fabricate
    def _ensure_media(self) -> None:
        pdir, vdir = MEDIA / "photos", MEDIA / "videos"
        pdir.mkdir(parents=True, exist_ok=True)
        vdir.mkdir(parents=True, exist_ok=True)
        self.root = MEDIA
        self.photo_paths, self.video_paths, self.vdur = {}, {}, {}
        for i in range(N_PHOTOS):
            p = pdir / f"IMG_{i:04d}.jpg"
            if not p.exists():
                _make_photo(p, i)
            self.photo_paths[f"p{i:03d}"] = p
        for i in range(N_VIDEOS):
            p = vdir / f"CLIP_{i:03d}.mp4"
            self.vdur[f"v{i:03d}"] = (media.probe_video(p) or {}).get("duration") if p.exists() else None
            if not self.vdur[f"v{i:03d}"]:
                self.vdur[f"v{i:03d}"] = _make_video(p, i)
            self.video_paths[f"v{i:03d}"] = p

    def _fabricate(self) -> None:
        rows = []
        for i, (k, p) in enumerate(self.photo_paths.items()):
            r = _rng("row", i)
            fl = {f for f in S.PHOTO_FLAGS if r.random() < 0.12}
            rec = dict(w=640, h=400, objects={r.choice(OBJECTS): 1} if r.random() < 0.3 else {}, faces=[], n_people=0)
            people = r.choice([0, 1, 1, 2, 2, 3, 5])
            rows.append(dict(key=k, path=str(p), name=p.name, rec=rec, score=r.uniform(35, 98) - 12 * len(fl), flags=fl,
                             people=people, face_angle=r.choice(S.FACE_ANGLES) if people else "no_face",
                             cam_angle=r.choice(S.CAM_ANGLES), shot_size=r.choice(S.SHOT_SIZES), sharp=r.uniform(8, 300),
                             mean=r.uniform(30, 230), min_ear=r.uniform(0.1, 0.4), max_mar=r.uniform(0.05, 0.6),
                             max_yaw=r.uniform(0, 60), dup_group=None, dup_best=True, dup_n=1,
                             q_sharp=r.uniform(0.2, 1), q_exposure=r.uniform(0.3, 1), q_eyes=r.choice([1, 1, 1, 0.5, 0])))
        for g in range(8):                                    # fake near-duplicate pairs/triples
            grp = rows[g * 7: g * 7 + _rng("g", g).choice([2, 3])]
            grp.sort(key=lambda r: -r["score"])
            for n, r in enumerate(grp):
                r["dup_group"], r["dup_best"], r["dup_n"] = g + 1, n == 0, len(grp)
        lib = PhotoLibrary.__new__(PhotoLibrary)
        lib.rows, lib.by_key, lib.n_dup_groups = rows, {r["key"]: r for r in rows}, 8
        self.photos = lib

        vrows = []
        for i, (k, p) in enumerate(self.video_paths.items()):
            r = _rng("vrow", i)
            dur = float(self.vdur[k])
            n = max(2, int(dur))
            t = np.arange(n, dtype="float32")
            motion = np.abs(np.random.default_rng(i).normal(0.008 + 0.012 * (i % 3 == 2), 0.004, n)).astype("float32")
            fl = {"shaky"} if i % 3 == 2 else set()
            if i == 4:
                fl.add("underexposed")
            segs = [S.Segment(start=1.0, end=min(dur, 1.0 + dur * 0.5))] if i % 3 != 2 else [S.Segment(start=0.0, end=min(dur, 3.0))]
            a = dict(s_t=t, s_lap=np.full(n, 90.0 + 40 * i, "float32"), s_mean=np.full(n, 120.0, "float32"), s_motion=motion,
                     s_emb=np.random.default_rng(i % 4).normal(size=(n, 8)).astype("float32"))
            vrows.append(dict(id=k, path=str(p), name=p.name, rec=dict(duration=dur, fps=12.0, w=320, h=180),
                              a=a, duration=dur, score=r.uniform(40, 95) - 15 * len(fl), flags=fl, stability=float(1 - motion.mean() * 40),
                              sharp=90.0 + 40 * i, mean=120.0, unusable_fraction=r.uniform(0, 0.2), segments=segs,
                              motion=float(motion.mean()), usable=np.ones(n, bool), n_people_max=r.randint(0, 4),
                              q_sharp=r.uniform(0.4, 1), q_exposure=r.uniform(0.4, 1),
                              spans=[S.Span(start=0, end=round(dur * .3, 2), state="usable"),
                                     S.Span(start=round(dur * .3, 2), end=round(dur * .5, 2), state="shaky" if i % 2 else "usable"),
                                     S.Span(start=round(dur * .5, 2), end=round(dur * .65, 2), state="blurred" if i % 3 == 0 else "usable"),
                                     S.Span(start=round(dur * .65, 2), end=round(dur, 2), state="usable")],
                              dup_group=None, dup_best=True))
        vl = VideoLibrary.__new__(VideoLibrary)
        vl.rows, vl.by_id = vrows, {r["id"]: r for r in vrows}
        vl.th = {}
        vl.n_dup_groups = 0
        self.videos = vl

    # ---------------------------------------------------------------- library
    def open_folder(self, folder: str) -> S.OpenResult:
        self.folder = folder
        self._ensure_media()
        self.analyzed = False
        self.photos = self.videos = None
        self.generation += 1
        return S.OpenResult(folder=folder, photos=N_PHOTOS, videos=N_VIDEOS,
                            skipped=[S.SkippedFile(path=f"{folder}/broken.jpg", reason="corrupted image (dummy)")])

    def analyze(self, progress, cancelled) -> dict:
        total = N_PHOTOS + N_VIDEOS
        for i in range(0, total, 3):
            if cancelled():
                break
            progress(min(total, i + 3), total, f"dummy item {i + 1}/{total}")
            time.sleep(0.04)
        self._fabricate()
        self.analyzed = True
        self.generation += 1
        return dict(analyzed=total, failed=[])

    def rebuild(self) -> None:
        self.generation += 1

    def summary(self) -> S.Summary:
        s = S.Summary(folder=self.folder or None, photos=len(self.photo_paths), videos=len(self.video_paths), backend=self.name)
        if self.analyzed and self.photos and self.videos:
            s.analyzed_photos, s.analyzed_videos = len(self.photos.rows), len(self.videos.rows)
            s.photo_dup_groups = 8
            for r in self.photos.rows:
                for f in r["flags"]:
                    s.photo_flags[f] = s.photo_flags.get(f, 0) + 1
            for r in self.videos.rows:
                for f in r["flags"]:
                    s.video_flags[f] = s.video_flags.get(f, 0) + 1
        return s

    # ---------------------------------------------------------------- media
    def thumb(self, key: str, size: int) -> bytes:
        if key in self.photo_paths:
            return media.photo_thumb(self.photo_paths[key], f"dummy_{key}", size)
        return media.video_thumb(self.video_paths[key], f"dummy_{key}", self.vdur[key], size)

    def frame(self, video_id: str, t: float, size: int) -> bytes:
        return media.frame_at(self.video_paths[video_id], t, size)

    def media_path(self, item_id: str) -> Path:
        return self.photo_paths.get(item_id) or self.video_paths[item_id]

    # ---------------------------------------------------------------- photos
    def _need(self):
        if not self.analyzed:
            raise RuntimeError("Run Analyze first.")

    def _pick(self, tag: str, f: S.PhotoFilter | None, top_k: int) -> list[S.PhotoItem]:
        self._need()
        r = _rng(tag)
        rows = [x for x in self.photos.rows if f is None or PhotoLibrary.matches(x, f)]
        r.shuffle(rows)
        rows = rows[:top_k]
        sims = sorted((r.uniform(0.2, 0.9) for _ in rows), reverse=True)
        return [PhotoLibrary.item(x, s) for x, s in zip(rows, sims)]

    def list_photos(self, f):
        self._need()
        rows = self.photos.select(f)
        return S.PhotoListResponse(total=len(rows), items=[PhotoLibrary.item(r) for r in rows[: f.limit]])

    def photo_detail(self, key):
        self._need()
        return self.photos.detail(key)

    def search_photos_text(self, r):
        return self._pick(f"text|{r.query}", r.filter, r.top_k)

    def search_photos_person(self, r):
        return self._pick(f"person|{r.ref_path}", r.filter, min(r.top_k, 12))

    def search_photos_object(self, r):
        return self._pick(f"object|{r.ref_path}", r.filter, min(r.top_k, 15))

    def search_photos_pose(self, r):
        return self._pick(f"pose|{r.ref_path}", r.filter, r.top_k)

    def search_photos_smile(self, r):
        return self._pick(f"smile|{r.ref_path}", r.filter, min(r.top_k, 10))

    # ---------------------------------------------------------------- videos
    def list_videos(self, f):
        self._need()
        rows = self.videos.select(f)
        return S.VideoListResponse(total=len(rows), items=[VideoLibrary.item(r) for r in rows[: f.limit]])

    def video_detail(self, video_id):
        self._need()
        d = self.videos.detail(video_id)
        return d

    def _clips(self, tag: str, videos, tiers=False, boxes=False) -> S.ClipSearchResponse:
        self._need()
        out = []
        for v in self.videos.rows:
            if videos and v["id"] not in videos:
                continue
            r = _rng(tag, v["id"])
            for _ in range(r.randint(0, 3)):
                dur = v["duration"]
                s = r.uniform(0, max(0.1, dur - 3))
                e = min(dur, s + r.uniform(2, 4))
                sc = r.uniform(0.05, 0.95)
                out.append(S.Clip(video_id=v["id"], video=v["name"], start=round(s, 2), end=round(e, 2),
                                  peak_t=round((s + e) / 2, 2), score=round(sc, 3), hits=r.randint(1, 6),
                                  tier=("strong" if sc > 0.5 else "weak") if tiers else None,
                                  matched_by=["frame"], boxes=[S.Box(bbox=[0.3, 0.25, 0.6, 0.8], score=sc)] if boxes else []))
        out.sort(key=lambda c: -c.score)
        return S.ClipSearchResponse(clips=out, info=dict(dummy=True))

    def search_videos_moment(self, r):
        res = self._clips(f"moment|{r.query}", r.videos, tiers=True, boxes=True)
        res.info.update(prompts=[r.query, f"a photo of {r.query}"], best_probability=0.42)
        return res

    def search_videos_person(self, r):
        return self._clips(f"person|{r.photos}", r.videos)

    def search_videos_together(self, r):
        return self._clips(f"together|{r.photos}", r.videos)

    def search_videos_object(self, r):
        return self._clips(f"object|{r.photos}", r.videos, boxes=True)

    def noise_floor(self):
        return dict(floor=0.03, peaks={"dkkdkdkd": 0.017})

    # ---------------------------------------------------------------- reference helpers
    def query_objects(self, ref_path):
        return [S.QueryObject(index=0, name="bottle", bbox=[40, 40, 200, 300]),
                S.QueryObject(index=1, name="backpack", bbox=[260, 80, 420, 330])]

    def query_object_crop(self, ref_path, index):
        im = Image.new("RGB", (160, 220), PALETTE[index % len(PALETTE)])
        ImageDraw.Draw(im).text((10, 10), f"object {index}", fill=(255, 255, 255))
        return media.jpeg_bytes(im)

    # ---------------------------------------------------------------- export (really copies / cuts the fake files)
    def export(self, r, progress, cancelled):
        return run_export(r, lambda k: self.photo_paths.get(k),
                          lambda v: (self.video_paths[v], self.video_paths[v].name) if v in self.video_paths else None,
                          self.root, progress, cancelled)
