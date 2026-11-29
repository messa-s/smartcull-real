import os, tempfile
os.environ["SMARTCULL_HOME"] = tempfile.mkdtemp()
import time
import pytest
from fastapi.testclient import TestClient
from smartcull.api.app import create_app
from smartcull import schemas as S
from smartcull.dummy import DummyEngine


@pytest.fixture(scope="module")
def c():
    return TestClient(create_app(DummyEngine()))


def wait(c, job):
    for _ in range(200):
        j = c.get(f"/api/jobs/{job['id']}").json()
        if j["state"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("job timeout")


def test_flow(c, tmp_path):
    assert c.get("/api/health").json()["backend"] == "dummy"
    assert c.post("/api/photos/list", json={}).status_code == 409          # not analysed yet
    o = c.post("/api/library/open", json={"folder": "x"}).json()
    assert o["photos"] == 60 and o["videos"] == 6
    j = wait(c, c.post("/api/library/analyze").json())
    assert j["state"] == "done"
    s = c.get("/api/library/summary").json()
    assert s["analyzed_photos"] == 60

    r = c.post("/api/photos/list", json={"lacks": ["blurry"], "dedupe_best": True, "limit": 10}).json()
    assert r["total"] > 0 and len(r["items"]) <= 10
    key = r["items"][0]["key"]
    assert c.get(f"/api/photos/{key}").json()["key"] == key
    assert c.get(f"/api/thumb/{key}").headers["content-type"] == "image/jpeg"
    assert c.get(f"/api/media/{key}").status_code == 200

    for mode, body in [("text", {"query": "dog"}), ("person", {"ref_path": "a.jpg"}), ("object", {"ref_path": "a.jpg"}),
                       ("pose", {"ref_path": "a.jpg"}), ("smile", {"ref_path": "a.jpg"})]:
        assert c.post(f"/api/photos/search/{mode}", json=body).status_code == 200, mode

    v = c.post("/api/videos/list", json={}).json()
    assert v["total"] == 6
    vid = v["items"][0]["id"]
    assert len(c.get(f"/api/videos/{vid}").json()["timeline"]["t"]) > 0
    assert c.get(f"/api/frame/{vid}?t=1").headers["content-type"] == "image/jpeg"
    for mode, body in [("moment", {"query": "x"}), ("person", {"photos": ["a"]}), ("together", {"photos": ["a"]}),
                       ("object", {"photos": ["a"]})]:
        assert c.post(f"/api/videos/search/{mode}", json=body).status_code == 200, mode
    clips = c.post("/api/videos/search/moment", json={"query": "x"}).json()["clips"]
    assert c.post("/api/videos/noise-floor").json()["floor"]
    assert len(c.post("/api/query/objects", json={"ref_path": "a"}).json()) == 2

    ex = c.post("/api/export", json={"out_dir": str(tmp_path / "out"), "photos": [key],
                                     "clips": [{"video_id": clips[0]["video_id"], "start": clips[0]["start"], "end": clips[0]["end"]}],
                                     "videos": [vid]}).json()
    j = wait(c, ex)
    assert j["state"] == "done", j
    assert j["result"]["photos"] == 1 and j["result"]["videos"] == 1
    assert (tmp_path / "out" / "manifest.csv").exists()
    # empty folder and export inside the media folder are refused
    from smartcull.dummy import MEDIA
    for bad_dir in ("", str(MEDIA / "inside")):
        j = wait(c, c.post("/api/export", json={"out_dir": bad_dir, "photos": [key]}).json())
        assert j["state"] == "error", bad_dir

    p = c.put("/api/settings", json={"th": {"dup_sim": 0.9}}).json()
    assert p["th"]["dup_sim"] == 0.9


def test_review_video_search_without_analyzed_photos(tmp_path):
    engine = DummyEngine()
    engine.folder = str(tmp_path)
    engine.analyzed = True
    engine.photos = None
    clip = S.Clip(video_id="v1", video="clip.mp4", start=1, end=3, peak_t=2, score=0.8)
    engine.summary = lambda: S.Summary(folder=engine.folder, videos=1, analyzed_videos=1, backend=engine.name)
    engine.search_videos_moment = lambda _r: S.ClipSearchResponse(clips=[clip], info={"dummy": True})
    engine.search_videos_person = lambda _r: S.ClipSearchResponse(clips=[clip])
    client = TestClient(create_app(engine))

    for body in ({"text": "a person"}, {"ref_path": "reference.jpg"}):
        response = client.post("/api/review/search", json=body)
        assert response.status_code == 200, response.text
        assert response.json()["items"] == []
        assert len(response.json()["moments"]) == 1


def test_review_layer(c, tmp_path):
    c.post("/api/library/open", json={"folder": str(tmp_path)})
    wait(c, c.post("/api/library/analyze").json())
    cnt = c.get("/api/review/counts").json()
    assert cnt["analyzed"] and cnt["all"] == 66 and cnt["videos"] == 6 and cnt["keep_total"] > 0

    r = c.get("/api/review/items", params={"view": "all", "limit": 20}).json()
    assert r["total"] == 66 and len(r["items"]) == 20
    for view in ("recommended", "rejected", "duplicates", "videos"):
        assert c.get("/api/review/items", params={"view": view}).json()["total"] > 0, view
    assert c.get("/api/review/items", params={"hide_blurry": True, "people": "3-5", "angle": "side", "sort": "score"}).status_code == 200

    t = r["items"][0]
    before = c.get("/api/review/counts").json()
    new = "reject" if t["status"] == "keep" else "keep"
    c.post("/api/review/decide", json={"ids": [t["id"]], "state": new})
    again = [x for x in c.get("/api/review/items", params={"limit": 200}).json()["items"] if x["id"] == t["id"]][0]
    assert again["status"] == new and again["decided"]
    c.post("/api/review/decide", json={"ids": [t["id"]], "state": "auto"})

    s = c.post("/api/review/search", json={"text": "a dog"}).json()
    assert s["items"] and all(i["label"].startswith("Match") for i in s["items"]) and s["moments"] is not None
    assert c.post("/api/review/search", json={"ref_path": "x.jpg"}).status_code == 200
    assert c.post("/api/review/search", json={}).status_code == 400

    v = c.get("/api/review/items", params={"view": "videos"}).json()["items"][0]
    d = c.get(f"/api/videos/{v['id']}").json()
    assert d["spans"] and d["spans"][0]["state"] in ("usable", "shaky", "blurred")
    clips = c.post("/api/review/clips", json={"action": "add", "clip": {"video_id": v["id"], "start": 1, "end": 3}}).json()
    assert len(clips) == 1 and c.get("/api/review/counts").json()["keep_clips"] == 1

    j = wait(c, c.post("/api/review/export", json={"out_dir": str(tmp_path / "exp"), "subfolder": "Selects"}).json())
    assert j["state"] == "done" and j["result"]["clips"] == 1 and j["result"]["photos"] > 0, j
    c.post("/api/review/clips", json={"action": "remove", "clip": {"video_id": v["id"], "start": 1, "end": 3}})


def test_extras(c, tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.jpg").write_bytes(b"x")
    d = c.get("/api/fs/list", params={"path": str(tmp_path)}).json()
    assert d["path"] == str(tmp_path) and [x["name"] for x in d["dirs"]] == ["sub"] and d["photos"] == 1 and d["shortcuts"]
    assert c.get("/api/fs/list", params={"path": str(tmp_path / "nope" / "deeper")}).json()["path"]
    assert c.post("/api/fs/mkdir", json={"path": str(tmp_path), "name": "New"}).json()["path"].endswith("New")
    up = c.post("/api/library/upload", data={"session": "My Drop", "paths": ["Trip/a.jpg", "../../evil.jpg", "Trip/notes.txt"]},
                files=[("files", ("a.jpg", b"1", "image/jpeg")), ("files", ("evil.jpg", b"2", "image/jpeg")), ("files", ("notes.txt", b"3", "text/plain"))]).json()
    assert up["saved"] == 2 and up["skipped"] == 1 and "My Drop" in up["dir"]
    from pathlib import Path
    assert (Path(up["dir"]) / "Trip" / "a.jpg").exists() and (Path(up["dir"]) / "evil.jpg").exists()   # '..' stripped, stays inside
    ref = c.post("/api/refs/upload", files={"file": ("p.jpg", b"123", "image/jpeg")}).json()
    assert ref["path"].endswith(".jpg")
    assert c.post("/api/refs/upload", files={"file": ("p.exe", b"123", "application/x")}).status_code == 400
    c.post("/api/library/open", json={"folder": "dummy"})
    assert c.get("/api/recent").json() == [] or isinstance(c.get("/api/recent").json(), list)
    assert c.put("/api/prefs", json={"export_dir": "/x"}).json()["export_dir"] == "/x"
    assert c.get("/").status_code == 200 and "SmartCull" in c.get("/").text
    assert c.get("/static/app.js").status_code == 200 and c.get("/static/app.css").status_code == 200
