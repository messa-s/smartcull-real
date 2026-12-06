"""Live integration smoke test for the real engine and the bundled Python runtime.

Run on a Windows runner with the app's first-launch venv active and PYTHONPATH set to
the packaged app source directory.
"""
from __future__ import annotations

import os
import tempfile
import time
import sys
from pathlib import Path

os.environ.setdefault("SMARTCULL_HOME", str(Path(tempfile.gettempdir()) / "smartcull-real-smoke"))

import cv2
import numpy as np
import onnxruntime as ort
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from smartcull.api.app import create_app
from smartcull.config import SETTINGS
from smartcull.engine.models import Models
from smartcull.engine.real import RealEngine


def make_samples(root: Path) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    photos = []
    for i, color in enumerate(((35, 110, 210), (220, 110, 35), (45, 175, 95))):
        image = Image.new("RGB", (640, 480), color)
        draw = ImageDraw.Draw(image)
        for x in range(0, 640, 32):
            draw.line((x, 0, 639 - x, 479), fill=(240, 230, 80), width=4)
        draw.rectangle((70 + i * 12, 90, 260 + i * 12, 350), outline=(255, 255, 255), width=10)
        draw.ellipse((330, 120 + i * 8, 540, 330 + i * 8), fill=(20, 25, 35))
        path = root / f"placeholder_{i}.jpg"
        image.save(path, quality=90)
        photos.append(path)

    for i in range(2):
        path = root / f"placeholder_{i}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (320, 180))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not create placeholder MP4 media")
        for frame_no in range(24):
            frame = np.full((180, 320, 3), (35 + i * 90, 80, 150), dtype=np.uint8)
            x = 25 + frame_no * 11
            cv2.rectangle(frame, (x, 50), (min(x + 55, 319), 125), (245, 235, 90), -1)
            cv2.putText(frame, f"sample {i} / {frame_no}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (255, 255, 255), 1)
            writer.write(frame)
        writer.release()
    return photos


def wait_job(client: TestClient, job: dict, timeout: int = 1800) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get(f"/api/jobs/{job['id']}").json()
        if state["state"] != "running":
            return state
        time.sleep(1)
    raise TimeoutError(f"Job {job['kind']} did not finish in {timeout}s")


def main() -> None:
    assert sys.prefix != sys.base_prefix, "Real engine integration must run from the app's venv"
    torch.set_num_threads(2)
    assert torch.version.cuda, "The installed torch build is not CUDA-enabled"
    assert not torch.cuda.is_available(), "This integration job is expected to exercise CPU fallback"
    assert "CPUExecutionProvider" in ort.get_available_providers()
    print(f"GPU libraries installed; CUDA unavailable, exercising CPU fallback. ORT providers: {ort.get_available_providers()}")

    SETTINGS.update(index={
        "use_gpu": True,
        "video_sample_fps": 1.0,
        "video_max_width": 320,
        "max_side": 640,
        "opt_faces": True,
        "photo_extra_features": True,
        "opt_duplicates": True,
        "opt_text_index": True,
    })
    models = Models(use_gpu=True)
    assert models.device == "cpu", f"Expected CPU fallback, got {models.device}"

    with tempfile.TemporaryDirectory(prefix="smartcull-real-engine-") as temp:
        base = Path(temp)
        media_dir = base / "media"
        photos = make_samples(media_dir)
        sample = Image.open(photos[0]).convert("RGB")
        bgr = cv2.cvtColor(np.asarray(sample), cv2.COLOR_RGB2BGR)

        # Load and execute every model family used by the real engine. These calls
        # download model weights on a clean runner and verify real inference outputs.
        faces = models.faces(bgr)
        objects = models.objects(bgr)
        poses = models.poses(bgr)
        image_vectors = models.embed_images([sample])
        text_vectors = models.embed_text(["a colorful geometric photograph"])
        crop_vectors = models.embed_crops([bgr[80:360, 80:360]])
        assert image_vectors.shape[0] == text_vectors.shape[0] == crop_vectors.shape[0] == 1
        assert np.isfinite(image_vectors).all() and np.isfinite(text_vectors).all() and np.isfinite(crop_vectors).all()
        assert models.face_app is not None and models.yolo is not None and models.yolo_pose is not None
        assert models.siglip is not None and models.dino is not None
        print(f"Live model inference passed: {len(faces)} faces, {len(objects)} objects, {len(poses)} poses")

        engine = RealEngine(models=models)
        client = TestClient(create_app(engine))
        assert client.get("/api/health").json()["backend"] == "real"
        assert client.get("/").status_code == 200 and "SmartCull" in client.get("/").text
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/api/fs/list", params={"path": str(media_dir)}).json()["photos"] == 3
        assert client.put("/api/prefs", json={"export_dir": str(base / "export")}).json()["export_dir"] == str(base / "export")
        assert isinstance(client.get("/api/recent").json(), list)
        opened = client.post("/api/library/open", json={"folder": str(media_dir)})
        assert opened.status_code == 200, opened.text
        assert opened.json()["photos"] == 3 and opened.json()["videos"] == 2

        analyzed = wait_job(client, client.post("/api/library/analyze").json())
        assert analyzed["state"] == "done", analyzed
        assert analyzed["result"]["failed"] == [], analyzed["result"]
        summary = client.get("/api/library/summary").json()
        assert summary["backend"] == "real" and summary["analyzed_photos"] == 3 and summary["analyzed_videos"] == 2

        listed = client.post("/api/photos/list", json={"limit": 20}).json()
        assert listed["total"] == 3 and len(listed["items"]) == 3
        photo = listed["items"][0]
        assert client.get(f"/api/photos/{photo['key']}").status_code == 200
        assert client.get(f"/api/thumb/{photo['key']}").headers["content-type"] == "image/jpeg"
        assert client.get(f"/api/media/{photo['key']}").status_code == 200
        assert client.get("/api/query/ref-image", params={"path": str(photos[0])}).status_code == 200
        uploaded_ref = client.post("/api/refs/upload", files={"file": ("reference.jpg", photos[0].read_bytes(), "image/jpeg")})
        assert uploaded_ref.status_code == 200 and uploaded_ref.json()["path"].endswith(".jpg")
        assert client.post("/api/query/objects", json={"ref_path": str(photos[0])}).status_code == 200
        assert client.get("/api/query/object-crop", params={"ref_path": str(photos[0])}).headers["content-type"] == "image/jpeg"
        assert client.post("/api/photos/search/text", json={"query": "colorful geometric image"}).status_code == 200
        assert client.post("/api/photos/search/object", json={"ref_path": str(photos[0])}).status_code == 200
        # Synthetic references intentionally contain no recognizable faces/persons.
        # The real search endpoints must return their documented validation response.
        assert client.post("/api/photos/search/person", json={"ref_path": str(photos[0])}).status_code == 400
        assert client.post("/api/photos/search/pose", json={"ref_path": str(photos[0])}).status_code == 400
        assert client.post("/api/photos/search/smile", json={"ref_path": str(photos[0])}).status_code == 400
        changed = client.put("/api/settings", json={"th": {"dup_sim": 0.91}})
        assert changed.status_code == 200 and changed.json()["th"]["dup_sim"] == 0.91

        videos = client.post("/api/videos/list", json={"limit": 10}).json()["items"]
        assert len(videos) == 2
        video = videos[0]
        detail = client.get(f"/api/videos/{video['id']}").json()
        assert detail["timeline"]["t"]
        assert client.get(f"/api/frame/{video['id']}", params={"t": 1}).headers["content-type"] == "image/jpeg"
        assert client.get(f"/api/media/{video['id']}").status_code == 200
        assert client.post("/api/videos/search/moment", json={"query": "moving yellow shape", "floor": 0}).status_code == 200
        assert client.post("/api/videos/search/object", json={"photos": [str(photos[0])], "thr_low": 0}).status_code == 200
        assert client.post("/api/videos/noise-floor").status_code == 200
        assert client.post("/api/videos/search/person", json={"photos": [str(photos[0])]}).status_code == 400
        assert client.post("/api/videos/search/together", json={"photos": [str(photos[0])]}).status_code == 400

        review = client.get("/api/review/items", params={"view": "all", "limit": 20}).json()
        assert review["total"] == 5
        assert client.post("/api/review/decide", json={"ids": [photo["key"]], "state": "keep"}).status_code == 200
        clip = {"video_id": video["id"], "start": 0.5, "end": 2.5}
        assert len(client.post("/api/review/clips", json={"action": "add", "clip": clip}).json()) == 1
        search = client.post("/api/review/search", json={"text": "geometric scene"})
        assert search.status_code == 200, search.text
        export_dir = base / "export"
        exported = wait_job(client, client.post("/api/review/export", json={"out_dir": str(export_dir)}).json())
        assert exported["state"] == "done", exported
        assert exported["result"]["photos"] >= 1 and exported["result"]["clips"] == 1, exported["result"]
        assert (export_dir / "manifest.csv").exists()
        assert list((export_dir / "clips").glob("*.mp4"))
        print("Real engine API, review, and export flows passed with generated placeholder media")


if __name__ == "__main__":
    main()
