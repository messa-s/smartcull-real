"""All heavy models behind one lazy wrapper: InsightFace (faces), YOLO (people/objects/pose),
SigLIP (text-image), DINOv2 (object instances). Nothing is imported until first use."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
import threading

import numpy as np

from ..config import SETTINGS
from ..log import get as _get, loading

log = _get("models")


@dataclass
class Face:
    bbox: tuple[float, float, float, float]
    det: float
    emb: np.ndarray                      # 512, L2-normalised (ArcFace)
    lm68: np.ndarray | None = None       # 68x3 landmarks (iBUG order) or None
    pose: tuple[float, float, float] | None = None   # pitch, yaw, roll (degrees)
    kps5: np.ndarray | None = None       # 5x2 detector keypoints


@dataclass
class Obj:
    name: str
    conf: float
    bbox: tuple[int, int, int, int]


SIGLIP_ID = "google/siglip-base-patch16-224"
DINO_ID = "facebook/dinov2-base"


class Models:
    def __init__(self, use_gpu: bool = False):
        import torch
        self.torch = torch
        self.use_gpu = use_gpu
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        self.yolo_device = 0 if self.device == "cuda" else "cpu"
        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True
        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._text_lock = threading.Lock()
        log.info("Model device: %s%s", self.device, "" if self.device == "cuda" or not use_gpu else " (GPU requested but CUDA is not available)")

    # ---- loaders -------------------------------------------------------------
    @cached_property
    def face_app(self):
        from insightface.app import FaceAnalysis
        import onnxruntime as ort
        gpu = self.device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
        with loading(f"InsightFace buffalo_l ({'GPU' if gpu else 'CPU'})"):
            app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu
                               else ["CPUExecutionProvider"])
            app.prepare(ctx_id=0 if gpu else -1, det_size=(640, 640))
        return app

    @cached_property
    def yolo(self):
        from ultralytics import YOLO
        with loading(f"YOLO {SETTINGS.index['yolo_model']}"):
            return YOLO(SETTINGS.index["yolo_model"])

    @cached_property
    def yolo_pose(self):
        from ultralytics import YOLO
        with loading(f"YOLO pose {SETTINGS.index['yolo_pose_model']}"):
            return YOLO(SETTINGS.index["yolo_pose_model"])

    @cached_property
    def siglip(self):
        from transformers import AutoModel, AutoProcessor
        with loading(f"SigLIP {SIGLIP_ID} (first run downloads weights)"):
            m = AutoModel.from_pretrained(SIGLIP_ID).to(self.device).eval()
            return m, AutoProcessor.from_pretrained(SIGLIP_ID)

    @cached_property
    def dino(self):
        from transformers import AutoImageProcessor, AutoModel
        with loading(f"DINOv2 {DINO_ID} (first run downloads weights)"):
            m = AutoModel.from_pretrained(DINO_ID).to(self.device).eval()
            if self.device == "cuda":
                m = m.half()
            return m, AutoImageProcessor.from_pretrained(DINO_ID)

    @cached_property
    def emb_dim(self) -> int:
        return self.siglip[0].config.vision_config.hidden_size

    @cached_property
    def obj_dim(self) -> int:
        return self.dino[0].config.hidden_size

    @property
    def class_names(self) -> list[str]:
        n = self.yolo.names
        return [n[i] for i in range(len(n))]

    # ---- SigLIP --------------------------------------------------------------
    @staticmethod
    def _t(o):
        return o if hasattr(o, "shape") else o.pooler_output

    def embed_images(self, pils, bs: int = 16) -> np.ndarray:
        torch = self.torch
        if not pils:
            return np.zeros((0, self.emb_dim), "float32")
        m, proc = self.siglip
        out = []
        with torch.inference_mode():
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    for i in range(0, len(pils), bs):
                        x = proc(images=pils[i:i + bs], return_tensors="pt").to(self.device)
                        f = torch.nn.functional.normalize(self._t(m.get_image_features(**x)).float(), dim=-1)
                        out.append(f.cpu().numpy())
            else:
                for i in range(0, len(pils), bs):
                    x = proc(images=pils[i:i + bs], return_tensors="pt").to(self.device)
                    f = torch.nn.functional.normalize(self._t(m.get_image_features(**x)), dim=-1)
                    out.append(f.cpu().numpy())
        return np.concatenate(out).astype("float32")

    def embed_text(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.emb_dim), "float32")
        cached: dict[str, np.ndarray] = {}
        missing: list[str] = []
        with self._text_lock:
            for t in texts:
                v = self._text_cache.get(t)
                if v is not None:
                    self._text_cache.move_to_end(t)
                    cached[t] = v
                elif t not in missing:
                    missing.append(t)
        if missing:
            torch = self.torch
            m, proc = self.siglip
            with torch.inference_mode():
                x = proc(text=missing, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(self.device)
                f = torch.nn.functional.normalize(self._t(m.get_text_features(**x)), dim=-1).cpu().numpy().astype("float32")
            with self._text_lock:
                for t, vec in zip(missing, f):
                    self._text_cache[t] = vec
                    self._text_cache.move_to_end(t)
                    cached[t] = vec
                while len(self._text_cache) > 512:
                    self._text_cache.popitem(last=False)
        return np.stack([cached[t] for t in texts]).astype("float32")

    def calibrate(self, cos) -> np.ndarray:
        """SigLIP cosine -> real match probability (sigmoid(scale*cos + bias))."""
        m, _ = self.siglip
        scale = float(m.logit_scale.exp().item())
        bias = float(m.logit_bias.item())
        x = np.clip(scale * np.asarray(cos, np.float64) + bias, -50, 50)
        return 1.0 / (1.0 + np.exp(-x))

    # ---- DINOv2 (instance-level object embeddings) ---------------------------
    def embed_crops(self, crops_bgr: list[np.ndarray], chunk: int = 64) -> np.ndarray:
        import cv2
        torch = self.torch
        if not crops_bgr:
            return np.zeros((0, self.obj_dim), "float32")
        m, proc = self.dino
        dt = torch.float16 if self.device == "cuda" else torch.float32
        outs = []
        with torch.inference_mode():
            for i in range(0, len(crops_bgr), chunk):
                rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr[i:i + chunk]]
                inp = proc(images=rgb, return_tensors="pt")
                o = m(pixel_values=inp["pixel_values"].to(device=self.device, dtype=dt)).last_hidden_state[:, 0]
                outs.append(torch.nn.functional.normalize(o.float(), dim=-1).cpu().numpy())
        return np.ascontiguousarray(np.concatenate(outs), dtype=np.float32)

    # ---- InsightFace ---------------------------------------------------------
    def faces(self, bgr: np.ndarray) -> list[Face]:
        out = []
        for f in self.face_app.get(bgr):
            pose = getattr(f, "pose", None)
            out.append(Face(
                bbox=tuple(float(v) for v in f.bbox), det=float(f.det_score), emb=f.normed_embedding.astype("float32"),
                lm68=getattr(f, "landmark_3d_68", None),
                pose=tuple(float(v) for v in pose) if pose is not None else None,
                kps5=getattr(f, "kps", None)))
        return out

    # ---- YOLO ----------------------------------------------------------------
    def objects(self, bgr: np.ndarray, conf: float = 0.35) -> list[Obj]:
        r = self.yolo(bgr, verbose=False, conf=conf, device=self.yolo_device)[0]
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            out.append(Obj(r.names[int(b.cls)], float(b.conf), (x1, y1, x2, y2)))
        return out

    def poses(self, bgr: np.ndarray) -> list[dict]:
        r = self.yolo_pose(bgr, verbose=False, conf=0.35, device=self.yolo_device)[0]
        if r.keypoints is None or r.keypoints.conf is None:
            return []
        return [dict(kp=kp.tolist(), cf=cf.tolist())
                for kp, cf in zip(r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy())]
