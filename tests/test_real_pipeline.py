import os, tempfile
os.environ["SMARTCULL_HOME"] = tempfile.mkdtemp()
import cv2, numpy as np
from pathlib import Path
from PIL import Image
from smartcull import schemas as S
from smartcull.config import SETTINGS
from smartcull.engine.real import RealEngine
from smartcull.engine.photos import derive
from smartcull.engine.videos import VideoLibrary, derive_video
from tests.fake_models import FakeModels


def test_quality_checks_can_be_disabled():
    photo = dict(faces=[], n_people=0, w=320, h=180, lap=0.0, mean=10.0, contrast=0.0,
                 pct_dark=1.0, pct_bright=0.0, poses=[])
    result = derive(photo, SETTINGS.th, quality_enabled=False)
    assert result["score"] == 50.0
    assert not result["flags"] & {"blurry", "underexposed", "overexposed", "low_contrast", "low_res"}

    video_meta = {"duration": 4.0, "sample_fps": 1.0}
    video_arrays = {
        "s_t": np.array([0.0, 1.0, 2.0, 3.0]), "s_lap": np.zeros(4), "s_mean": np.full(4, 10.0),
        "s_motion": np.zeros(4), "s_contrast": np.zeros(4), "s_pdark": np.ones(4),
        "s_pbright": np.zeros(4), "s_npeople": np.zeros(4, dtype="int32"),
    }
    video = derive_video(video_meta, video_arrays, SETTINGS.th, quality_enabled=False)
    assert video["score"] == 50.0 and video["flags"] == set()
    assert video["segments"][0].start == 0 and video["segments"][0].end == 4
    assert video["usable"].all()


def test_video_search_uses_best_expanded_prompt():
    models = FakeModels()
    prompts = ["a person", "a photo of a person", "a someone", "a individual"]
    text_embs = models.embed_text(prompts)
    sample = text_embs[1:2]
    expected = models.calibrate(sample @ text_embs.T).max(axis=1)

    scores = VideoLibrary(models, SETTINGS.th)._probs(prompts, sample)

    assert np.allclose(scores, expected)


def make_media(root: Path):
    yy, xx = np.mgrid[0:600, 0:900]
    base = np.stack([xx / 900 * 255, yy / 600 * 255, (xx + yy) / 1500 * 255], -1).astype("uint8")
    for i in range(3):                                   # near-duplicates
        Image.fromarray(np.clip(base.astype(int) + i, 0, 255).astype("uint8")).save(root / f"dup{i}.jpg")
    dark = np.full((600, 900, 3), 20, "uint8")
    cv2.circle(dark, (450, 300), 80, (90, 90, 90), -1)
    Image.fromarray(dark).save(root / "dark.jpg")
    chk = (((xx // 30 + yy // 30) % 2) * 255).astype("uint8")
    chk = np.stack([chk, chk // 2, 255 - chk], -1)
    Image.fromarray(cv2.GaussianBlur(chk, (0, 0), 25)).save(root / "blur.jpg")
    (root / "broken.jpg").write_bytes(b"not an image")
    (root / "raw.cr2").write_bytes(b"x")
    for n in range(2):
        vw = cv2.VideoWriter(str(root / f"clip{n}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
        for f in range(100):
            fr = np.full((180, 320, 3), 60 + 100 * n, np.uint8)
            cv2.circle(fr, (30 + 2 * f, 90), 20, (255, 255, 255), -1)
            vw.write(fr)
        vw.release()


def test_pipeline(tmp_path):
    src = tmp_path / "media"; src.mkdir()
    make_media(src)
    SETTINGS.update(index={"video_sample_fps": 1.0})
    e = RealEngine(models=FakeModels())
    o = e.open_folder(str(src))
    assert o.photos == 5 and o.videos == 2
    assert {Path(s.path).name for s in o.skipped} == {"broken.jpg", "raw.cr2"}
    res = e.analyze(lambda *a: None, lambda: False)
    assert res["failed"] == [], res
    s = e.summary()
    assert s.analyzed_photos == 5 and s.analyzed_videos == 2 and s.photo_dup_groups >= 1

    items = e.list_photos(S.PhotoFilter()).items
    assert any("underexposed" in i.flags for i in items if i.name == "dark.jpg")
    assert any("blurry" in i.flags for i in items if i.name == "blur.jpg")
    best = e.list_photos(S.PhotoFilter(dedupe_best=True)).items
    assert len(best) == len(items) - 2                     # 3 dups -> 1 kept
    d = e.photo_detail(items[0].key)
    assert d.key == items[0].key
    assert e.thumb(items[0].key, 128)[:2] == b"\xff\xd8"

    ref = str(src / "dup0.jpg")
    assert e.search_photos_text(S.TextSearchReq(query="a dog", top_k=5))
    pr = e.search_photos_person(S.RefSearchReq(ref_path=ref, thr=0.5))
    assert pr and pr[0].sim >= 0.5
    assert e.search_photos_pose(S.RefSearchReq(ref_path=ref))
    assert e.search_photos_smile(S.RefSearchReq(ref_path=ref, thr=0.5)) is not None
    assert e.search_photos_object(S.RefSearchReq(ref_path=str(src / "dark.jpg"))) is not None
    assert e.search_photos_text(S.TextSearchReq(query="x", filter=S.PhotoFilter(lacks=["blurry"], people_min=1)))

    vs = e.list_videos(S.VideoFilter()).items
    assert len(vs) == 2 and all(v.duration > 9 for v in vs)
    vd = e.video_detail(vs[0].id)
    assert len(vd.timeline["t"]) >= 9
    m = e.search_videos_moment(S.MomentReq(query="a person", floor=0.0))
    assert m.clips and m.clips[0].tier in ("strong", "weak") and m.clips[0].end > m.clips[0].start
    p = e.search_videos_person(S.PersonVideoReq(photos=[str(src / "dark.jpg")], thr_low=0.0, thr_high=0.0))
    assert p.clips is not None
    ob = e.search_videos_object(S.ObjectVideoReq(photos=[str(src / "dark.jpg")], thr_low=0.0, thr_high=0.0))
    assert ob.clips is not None
    try:
        e.search_videos_together(S.TogetherReq(photos=[ref]))
        assert False
    except ValueError:
        pass
    assert e.noise_floor()["floor"] is not None

    out = tmp_path / "export"
    r = e.export(S.ExportReq(out_dir=str(out), photos=[best[0].key], clips=[S.ClipRef(video_id=vs[0].id, start=1, end=3)],
                             videos=[vs[1].id]), lambda *a: None, lambda: False)
    assert r.photos == 1 and r.videos == 1 and r.clips == 1, r
    assert (out / "manifest.csv").exists() and any((out / "clips").glob("*.mp4"))
    try:
        e.export(S.ExportReq(out_dir=str(src / "inside"), photos=[best[0].key]), lambda *a: None, lambda: False)
        assert False
    except ValueError:
        pass
    assert (src / "dup0.jpg").exists()                      # originals untouched
    # re-open: results come back from cache with no re-analysis
    e2 = RealEngine(models=FakeModels())
    e2.open_folder(str(src))
    assert e2.summary().analyzed_photos == 5
    # threshold rebuild uses in-memory cache cleanly
    SETTINGS.update(th={"dup_sim": 0.99})
    e2.rebuild()
    assert e2.summary().analyzed_photos == 5


def test_scan_cache_and_optional_models_not_loaded(tmp_path):
    from smartcull.engine import media
    from smartcull.engine.photos import analyze_photo

    src = tmp_path / "media2"; src.mkdir()
    Image.new("RGB", (900, 700), (120, 140, 160)).save(src / "ok.jpg")
    p1, v1, s1, cache1, _ = media.scan_folder_cached(src, {})
    assert len(p1) == 1 and not v1 and not s1 and "ok.jpg" in cache1
    # Unchanged file reuses scan cache even if validation were not re-run
    p2, v2, s2, cache2, _ = media.scan_folder_cached(src, cache1)
    assert p2 == p1 and cache2 == cache1

    class NoEmbModels(FakeModels):
        @property
        def emb_dim(self):
            raise AssertionError("SigLIP should not be touched when embeddings are disabled")
        @property
        def obj_dim(self):
            raise AssertionError("DINOv2 should not be touched when no object crops exist")
        def objects(self, bgr, conf=0.35):
            return []

    idx = dict(SETTINGS.index, opt_faces=False, opt_duplicates=False, opt_text_index=False, photo_extra_features=False)
    meta, arrays = analyze_photo(src / "ok.jpg", NoEmbModels(), idx, SETTINGS.th)
    assert meta["w"] == 900 and arrays["img"].size == 0 and arrays["crop"].size == 0
