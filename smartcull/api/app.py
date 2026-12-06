"""FastAPI app: thin HTTP layer over an Engine (real or dummy). Sync routes run in FastAPI's threadpool."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import schemas as S
from ..config import SETTINGS
from ..engine import make_engine
from ..engine.base import Engine
import time

from .. import log as _log
from . import extras, review
from .jobs import JobManager

WEB = Path(__file__).resolve().parent.parent / "web"
QUIET = ("/static", "/api/thumb", "/api/frame", "/api/media", "/api/jobs", "/api/query/ref-image", "/api/query/object-crop")
log = _log.get("api")

JPEG = "image/jpeg"


def create_app(engine: Engine | None = None) -> FastAPI:
    _log.setup()
    eng = engine or make_engine()
    log.info("Engine: %s", eng.name)
    jobs = JobManager()
    app = FastAPI(title="SmartCull AI", version="1.0")
    app.state.engine, app.state.jobs = eng, jobs

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        t = time.perf_counter()
        resp = await call_next(request)          # errors are logged (with reason / traceback) by the exception handlers
        ms = (time.perf_counter() - t) * 1000
        path = request.url.path
        quiet = path == "/" or path.startswith(QUIET) or resp.status_code >= 400
        log.log(10 if quiet else 20, "%s %s -> %d (%.0f ms)", request.method, path, resp.status_code, ms)
        return resp

    @app.exception_handler(ValueError)
    async def _bad(request: Request, e: ValueError):
        log.warning("400 %s %s: %s", request.method, request.url.path, e)
        return JSONResponse({"detail": str(e)}, status_code=400)

    @app.exception_handler(KeyError)
    async def _missing(request: Request, e: KeyError):
        log.warning("404 %s %s: not found %s", request.method, request.url.path, e)
        return JSONResponse({"detail": f"not found: {e}"}, status_code=404)

    @app.exception_handler(FileNotFoundError)
    async def _nofile(request: Request, e: FileNotFoundError):
        log.warning("404 %s %s: file not found %s", request.method, request.url.path, e)
        return JSONResponse({"detail": f"file not found: {e}"}, status_code=404)

    @app.exception_handler(RuntimeError)
    async def _state(request: Request, e: RuntimeError):
        log.warning("409 %s %s: %s", request.method, request.url.path, e)
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(Exception)
    async def _boom(request: Request, e: Exception):
        log.exception("500 %s %s", request.method, request.url.path)
        return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, status_code=500)

    # ---------------------------------------------------------------- misc
    @app.get("/api/health")
    def health():
        return {"ok": True, "backend": eng.name}

    @app.get("/api/settings")
    def get_settings():
        return SETTINGS.as_dict()

    @app.put("/api/settings")
    def put_settings(p: S.SettingsPayload, rebuild: bool = True):
        reanalyze = SETTINGS.update(p.th, p.index)
        log.info("Settings updated (th: %s, index: %s)%s", sorted(p.th) or "-", p.index or "-", " - re-analysis needed" if reanalyze else "")
        if rebuild:
            eng.rebuild()
        return {**SETTINGS.as_dict(), "reanalyze_needed": reanalyze}

    @app.post("/api/settings/reset")
    def reset_settings():
        SETTINGS.reset()
        eng.rebuild()
        return SETTINGS.as_dict()

    # ---------------------------------------------------------------- library + jobs
    @app.post("/api/library/open", response_model=S.OpenResult)
    def open_folder(body: dict):
        log.info("Opening folder %s", body["folder"])
        r = eng.open_folder(body["folder"])
        log.info("Opened %s: %d photos, %d videos, %d skipped", r.folder, r.photos, r.videos, len(r.skipped))
        for s in r.skipped[:20]:
            log.warning("Skipped %s (%s)", s.path, s.reason)
        extras.record_recent(r.folder, r.photos, r.videos)
        return r

    @app.post("/api/library/analyze", response_model=S.Job)
    def analyze():
        if jobs.running("analyze"):
            raise RuntimeError("Analysis is already running.")
        return jobs.submit("analyze", eng.analyze)

    @app.get("/api/library/summary", response_model=S.Summary)
    def summary():
        return eng.summary()

    @app.get("/api/jobs", response_model=list[S.Job])
    def list_jobs():
        return jobs.latest()

    @app.get("/api/jobs/{job_id}", response_model=S.Job)
    def get_job(job_id: str):
        return jobs.get(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        jobs.get(job_id)
        jobs.stop(job_id)
        return {"ok": True}

    # ---------------------------------------------------------------- media
    @app.get("/api/thumb/{key}")
    def thumb(key: str, size: int = Query(240, ge=64, le=1600)):
        return Response(eng.thumb(key, size), media_type=JPEG, headers={"Cache-Control": "public, max-age=86400, immutable"})

    @app.get("/api/frame/{video_id}")
    def frame(video_id: str, t: float = 0.0, size: int = Query(360, ge=64, le=1600)):
        return Response(eng.frame(video_id, t, size), media_type=JPEG, headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/media/{item_id}")
    def media_file(item_id: str):
        p = eng.media_path(item_id)
        return FileResponse(p)                              # Range requests supported -> seekable playback

    # ---------------------------------------------------------------- photos
    @app.post("/api/photos/list", response_model=S.PhotoListResponse)
    def photos_list(f: S.PhotoFilter):
        return eng.list_photos(f)

    @app.get("/api/photos/{key}", response_model=S.PhotoDetail)
    def photo_detail(key: str):
        return eng.photo_detail(key)

    @app.post("/api/photos/search/text", response_model=list[S.PhotoItem])
    def s_text(r: S.TextSearchReq):
        return eng.search_photos_text(r)

    @app.post("/api/photos/search/person", response_model=list[S.PhotoItem])
    def s_person(r: S.RefSearchReq):
        return eng.search_photos_person(r)

    @app.post("/api/photos/search/object", response_model=list[S.PhotoItem])
    def s_object(r: S.RefSearchReq):
        return eng.search_photos_object(r)

    @app.post("/api/photos/search/pose", response_model=list[S.PhotoItem])
    def s_pose(r: S.RefSearchReq):
        return eng.search_photos_pose(r)

    @app.post("/api/photos/search/smile", response_model=list[S.PhotoItem])
    def s_smile(r: S.RefSearchReq):
        return eng.search_photos_smile(r)

    # ---------------------------------------------------------------- videos
    @app.post("/api/videos/list", response_model=S.VideoListResponse)
    def videos_list(f: S.VideoFilter):
        return eng.list_videos(f)

    @app.get("/api/videos/{video_id}", response_model=S.VideoDetail)
    def video_detail(video_id: str):
        return eng.video_detail(video_id)

    @app.post("/api/videos/search/moment", response_model=S.ClipSearchResponse)
    def v_moment(r: S.MomentReq):
        return eng.search_videos_moment(r)

    @app.post("/api/videos/search/person", response_model=S.ClipSearchResponse)
    def v_person(r: S.PersonVideoReq):
        return eng.search_videos_person(r)

    @app.post("/api/videos/search/together", response_model=S.ClipSearchResponse)
    def v_together(r: S.TogetherReq):
        return eng.search_videos_together(r)

    @app.post("/api/videos/search/object", response_model=S.ClipSearchResponse)
    def v_object(r: S.ObjectVideoReq):
        return eng.search_videos_object(r)

    @app.post("/api/videos/noise-floor")
    def v_noise():
        return eng.noise_floor()

    # ---------------------------------------------------------------- reference helpers
    @app.post("/api/query/objects", response_model=list[S.QueryObject])
    def q_objects(body: dict):
        return eng.query_objects(body["ref_path"])

    @app.get("/api/query/object-crop")
    def q_crop(ref_path: str, index: int = 0):
        return Response(eng.query_object_crop(ref_path, index), media_type=JPEG)

    @app.get("/api/query/ref-image")
    def q_ref(path: str, size: int = 240):
        from PIL import Image, ImageOps
        from ..engine.media import jpeg_bytes
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size, size))
            return Response(jpeg_bytes(im), media_type=JPEG)

    # ---------------------------------------------------------------- export
    @app.post("/api/export", response_model=S.Job)
    def export(r: S.ExportReq):
        def fn(progress, cancelled):
            return eng.export(r, progress, cancelled).model_dump()
        return jobs.submit("export", fn)

    extras.register(app)
    review.register(app, eng, jobs)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
