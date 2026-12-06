"""Review layer for the browser UI: unified photo+video tiles, auto recommendations, keep/reject decisions,
moment/person search, and export of everything marked "keep". Decisions are stored per library folder (by file path)."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Annotated

from fastapi import FastAPI, Query

from .. import log as _log
from .. import schemas as S
from ..config import APP_DIR
from ..engine.base import Engine
from .jobs import JobManager

log = _log.get("review")
PHOTO_FLAG_ORDER = ["blurry", "closed_eyes", "overexposed", "underexposed", "not_facing", "low_res", "open_mouth", "low_contrast"]
BAD_FLAGS = {"blurry", "closed_eyes", "overexposed", "underexposed", "not_facing"}


class Decisions:
    """keep / reject overrides (by absolute file path) + kept clips; auto status = recommended -> keep."""

    def __init__(self):
        self.folder: str | None = None
        self.items: dict[str, str] = {}
        self.clips: list[dict] = []
        self._tile_cache_key: tuple | None = None
        self._tile_cache: list[tuple[str, S.Tile]] = []
        (APP_DIR / "decisions").mkdir(exist_ok=True)

    def _file(self):
        return APP_DIR / "decisions" / (hashlib.md5((self.folder or "").encode()).hexdigest()[:12] + ".json")

    def bind(self, folder: str | None) -> None:
        if folder != self.folder:
            self.folder, self.items, self.clips = folder, {}, []
            if folder and self._file().exists():
                try:
                    d = json.loads(self._file().read_text())
                    self.items, self.clips = d.get("items", {}), d.get("clips", [])
                except Exception:
                    pass

    def save(self) -> None:
        if self.folder:
            self._file().write_text(json.dumps(dict(items=self.items, clips=self.clips)))


def _natural(s: str):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", s)]


def _fmt(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}" if sec < 3600 else f"{sec // 3600}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def photo_tile(it: S.PhotoItem, dec: Decisions) -> S.Tile:
    explicit = dec.items.get(it.path)
    label, tone = "", "info"
    flag = next((f for f in PHOTO_FLAG_ORDER if f in it.flags), None)
    if it.match is not None and it.sim is not None:
        label, tone = f"Match {round(it.match * 100)}%", "good"
    elif flag:
        label, tone = flag.replace("_", " ").capitalize(), "bad" if flag in BAD_FLAGS else "warn"
    elif it.dup_group:
        label, tone = ("Best of group", "good") if it.dup_best else (f"Duplicate of #{it.dup_group}", "warn")
    else:
        label = f"{it.people} people" if it.people > 1 else "1 person" if it.people == 1 else "Photo"
    return S.Tile(id=it.key, kind="photo", name=it.name, score=it.score, status=explicit or ("keep" if it.recommended else "reject"),
                  decided=explicit is not None, recommended=it.recommended, reason=it.reason, label=label, tone=tone,
                  badge=f"{it.score:.0f}", flags=it.flags, people=it.people, dup_group=it.dup_group, match=it.match,
                  q_sharp=it.q_sharp, q_exposure=it.q_exposure, q_eyes=it.q_eyes, face_angle=it.face_angle,
                  cam_angle=it.cam_angle, w=it.w, h=it.h)


def video_tile(v: S.VideoItem, dec: Decisions) -> S.Tile:
    explicit = dec.items.get(v.path)
    bad = next((f for f in ("shaky", "blurry", "mostly_unusable", "underexposed", "overexposed", "too_short") if f in v.flags), None)
    label = f"Video · {bad.replace('_', ' ')}" if bad else "Video · stable"
    return S.Tile(id=v.id, kind="video", name=v.name, score=v.score, status=explicit or ("keep" if v.recommended else "reject"),
                  decided=explicit is not None, recommended=v.recommended, reason=v.reason, label=label,
                  tone="warn" if bad else "good", badge=_fmt(v.duration), flags=v.flags, people=v.n_people_max,
                  dup_group=v.dup_group, duration=v.duration, q_sharp=v.q_sharp, q_exposure=v.q_exposure,
                  stability=v.stability, w=v.w, h=v.h)


def all_tiles(eng: Engine, dec: Decisions) -> list[S.Tile]:
    summary = eng.summary()
    dec.bind(summary.folder)
    ck = (
        id(eng),
        getattr(eng, "generation", 0),
        summary.folder,
        summary.analyzed_photos,
        summary.analyzed_videos,
        summary.photo_dup_groups,
        summary.video_dup_groups,
    )
    if dec._tile_cache_key != ck:
        base: list[tuple[str, S.Tile]] = []
        empty_dec = Decisions.__new__(Decisions)
        empty_dec.items = {}
        try:
            for i in eng.list_photos(S.PhotoFilter(limit=None)).items:
                base.append((i.path, photo_tile(i, empty_dec)))
        except RuntimeError:
            pass                                        # nothing analysed yet
        try:
            for v in eng.list_videos(S.VideoFilter(limit=None)).items:
                base.append((v.path, video_tile(v, empty_dec)))
        except RuntimeError:
            pass
        dec._tile_cache_key = ck
        dec._tile_cache = base
    if not dec.items:
        return [t for _, t in dec._tile_cache]
    out: list[S.Tile] = []
    for path, t in dec._tile_cache:
        explicit = dec.items.get(path)
        if explicit is not None:
            out.append(t.model_copy(update={"status": explicit, "decided": True}))
        else:
            out.append(t)
    return out


def apply_filters(tiles: list[S.Tile], f: S.ReviewFilters) -> list[S.Tile]:
    def ok(t: S.Tile) -> bool:
        fl = set(t.flags)
        if f.view == "recommended" and not t.recommended: return False
        if f.view == "rejected" and t.status != "reject": return False
        if f.view == "duplicates" and t.dup_group is None: return False
        if f.view == "videos" and t.kind != "video": return False
        if f.hide_blurry and "blurry" in fl: return False
        if f.hide_closed_eyes and "closed_eyes" in fl: return False
        if f.hide_exposure and fl & {"overexposed", "underexposed"}: return False
        if f.people != "any":
            lo, hi = {"0": (0, 0), "1": (1, 1), "2": (2, 2), "3-5": (3, 5), "6+": (6, 10 ** 6)}.get(f.people, (0, 10 ** 6))
            if not lo <= t.people <= hi: return False
        if f.exposure == "under" and "underexposed" not in fl: return False
        if f.exposure == "over" and "overexposed" not in fl: return False
        if f.exposure == "normal" and fl & {"overexposed", "underexposed"}: return False
        if f.angle != "any":
            if t.kind != "photo": return False
            if f.angle in ("frontal", "side", "up_down") and t.face_angle != f.angle: return False
            if f.angle in ("low_angle", "high_angle", "top_down") and t.cam_angle != f.angle: return False
            if f.angle == "hazy" and "low_contrast" not in fl: return False
        return True

    out = [t for t in tiles if ok(t)]
    if f.view == "duplicates":
        out.sort(key=lambda t: (t.dup_group or 0, -t.score))
    elif f.sort == "score":
        out.sort(key=lambda t: -t.score)
    elif f.sort == "score_asc":
        out.sort(key=lambda t: t.score)
    else:
        out.sort(key=lambda t: (t.kind == "video", _natural(t.name)))
    return out


def register(app: FastAPI, eng: Engine, jobs: JobManager) -> Decisions:
    dec = Decisions()
    app.state.decisions = dec

    @app.get("/api/review/counts", response_model=S.ReviewCounts)
    def counts():
        tiles = all_tiles(eng, dec)
        keep_p = sum(t.kind == "photo" and t.status == "keep" for t in tiles)
        keep_v = sum(t.kind == "video" and t.status == "keep" for t in tiles)
        return S.ReviewCounts(analyzed=bool(tiles), all=len(tiles), recommended=sum(t.recommended for t in tiles),
                              rejected=sum(t.status == "reject" for t in tiles),
                              duplicates=sum(t.dup_group is not None for t in tiles), videos=sum(t.kind == "video" for t in tiles),
                              keep_photos=keep_p, keep_videos=keep_v, keep_clips=len(dec.clips), keep_total=keep_p + keep_v + len(dec.clips))

    @app.get("/api/review/items", response_model=S.TileList)
    def items(f: Annotated[S.ReviewFilters, Query()], offset: int = 0, limit: int = 120):
        rows = apply_filters(all_tiles(eng, dec), f)
        return S.TileList(total=len(rows), items=rows[offset: offset + limit])

    @app.post("/api/review/search", response_model=S.ReviewSearchResp)
    def search(r: S.ReviewSearchReq):
        summary = eng.summary()
        dec.bind(summary.folder)
        if not summary.analyzed_photos and not summary.analyzed_videos:
            raise RuntimeError("No analysed photos or videos yet - run Analyze first.")
        moments, info = [], {}
        photos = []
        if r.text and r.text.strip():
            if summary.analyzed_photos:
                photos = eng.search_photos_text(S.TextSearchReq(query=r.text.strip(), top_k=r.top_k))
            if summary.analyzed_videos:
                res = eng.search_videos_moment(S.MomentReq(query=r.text.strip()))
                moments, info = res.clips, res.info
        elif r.ref_path:
            if summary.analyzed_photos:
                photos = eng.search_photos_person(S.RefSearchReq(ref_path=r.ref_path, top_k=r.top_k))
            if summary.analyzed_videos:
                moments = eng.search_videos_person(S.PersonVideoReq(photos=[r.ref_path])).clips
        else:
            raise ValueError("Type a description or upload a reference photo.")
        tiles = apply_filters([photo_tile(p, dec) for p in photos], r.model_copy(update={"view": "all", "sort": "none"}))
        tiles.sort(key=lambda t: -(t.match or 0))
        log.info("Search %s -> %d photo match(es), %d video moment(s)", repr(r.text) if r.text else f"person:{r.ref_path}", len(tiles), len(moments))
        return S.ReviewSearchResp(items=tiles, info=info, moments=[
            S.MomentOut(video_id=c.video_id, video=c.video, start=c.start, end=c.end, peak_t=c.peak_t, score=c.score, tier=c.tier)
            for c in moments])

    @app.post("/api/review/decide")
    def decide(r: S.DecideReq):
        dec.bind(eng.summary().folder)
        for i in r.ids:
            path = str(eng.media_path(i))
            if r.state == "auto":
                dec.items.pop(path, None)
            else:
                dec.items[path] = r.state
        dec.save()
        log.info("Marked %d item(s) as %s", len(r.ids), r.state)
        return {"ok": True}

    @app.get("/api/review/clips")
    def clips():
        dec.bind(eng.summary().folder)
        return dec.clips

    @app.post("/api/review/clips")
    def clip_decision(r: S.ClipDecision):
        dec.bind(eng.summary().folder)
        c = r.clip.model_dump()
        same = lambda x: x["video_id"] == c["video_id"] and abs(x["start"] - c["start"]) < 0.05 and abs(x["end"] - c["end"]) < 0.05
        dec.clips = [x for x in dec.clips if not same(x)]
        if r.action == "add":
            dec.clips.append(c)
        dec.save()
        log.info("Clip %s: %s %.1f-%.1f (%d kept clip(s) total)", r.action, r.clip.video_id, r.clip.start, r.clip.end, len(dec.clips))
        return dec.clips

    @app.post("/api/review/export", response_model=S.Job)
    def export_kept(r: S.ExportKept):
        tiles = all_tiles(eng, dec)
        req = S.ExportReq(out_dir=r.out_dir, subfolder=r.subfolder, reencode=r.reencode,
                          photos=[t.id for t in tiles if t.kind == "photo" and t.status == "keep"],
                          videos=[t.id for t in tiles if t.kind == "video" and t.status == "keep"],
                          clips=[S.ClipRef(**c) for c in dec.clips])
        if not (req.photos or req.videos or req.clips):
            raise ValueError("Nothing is marked keep yet.")
        log.info("Export requested: %d photos, %d videos, %d clips -> %s", len(req.photos), len(req.videos), len(req.clips), r.out_dir)
        return jobs.submit("export", lambda progress, cancelled: eng.export(req, progress, cancelled).model_dump())

    return dec
