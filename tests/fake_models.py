"""Tiny stand-in for engine.models.Models so the REAL pipeline logic can be tested without downloading models."""
import hashlib
import numpy as np
import cv2
from smartcull.engine.models import Face, Obj


def _proj(seed, din, dout):
    return np.random.default_rng(seed).normal(size=(din, dout)).astype("float32")


def _norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


class FakeModels:
    emb_dim = 32
    obj_dim = 32
    class_names = ["person", "dog", "bottle"]

    def __init__(self):
        self.P_img, self.P_face, self.P_obj = _proj(1, 48, 32), _proj(2, 64, 512), _proj(3, 48, 32)

    def _feat(self, arr):
        return cv2.resize(np.asarray(arr), (4, 4), interpolation=cv2.INTER_AREA).astype("float32").reshape(-1) / 255 - 0.5

    def embed_images(self, pils, bs=16):
        if not pils:
            return np.zeros((0, 32), "float32")
        return _norm(np.stack([self._feat(np.asarray(p.convert("RGB"))) @ self.P_img for p in pils]))

    def embed_text(self, texts):
        out = []
        for t in texts:
            rng = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
            out.append(rng.normal(size=32))
        return _norm(np.array(out, "float32"))

    def calibrate(self, cos):
        return 1 / (1 + np.exp(-(10 * np.asarray(cos, np.float64) - 5)))

    def embed_crops(self, crops):
        if not crops:
            return np.zeros((0, 32), "float32")
        return _norm(np.stack([self._feat(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) @ self.P_obj for c in crops]))

    def faces(self, bgr):
        h, w = bgr.shape[:2]
        s = min(h, w) // 2
        cx, cy = w // 2, h // 2
        x1, y1, x2, y2 = cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2
        g = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        emb = _norm(cv2.resize(g, (8, 8)).astype("float32").reshape(-1) / 255 @ self.P_face)
        lm = np.zeros((68, 3), "float32")

        def eye(c, base):
            ex, ey, ew, eh = c[0], c[1], s * 0.12, s * 0.05
            pts = [(ex - ew, ey), (ex - ew / 2, ey - eh), (ex + ew / 2, ey - eh), (ex + ew, ey), (ex + ew / 2, ey + eh), (ex - ew / 2, ey + eh)]
            lm[base:base + 6, :2] = pts
        eye((cx - s * 0.2, cy - s * 0.1), 36)
        eye((cx + s * 0.2, cy - s * 0.1), 42)
        mx, my, mw, mh = cx, cy + s * 0.25, s * 0.15, s * 0.04
        lm[48:60, :2] = [(mx + mw * np.cos(a), my + mh * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
        lm[60:68, :2] = [(mx - mw, my), (mx - mw / 2, my - mh), (mx, my - mh), (mx + mw / 2, my - mh),
                         (mx + mw, my), (mx + mw / 2, my + mh), (mx, my + mh), (mx - mw / 2, my + mh)]
        kps = np.array([[cx - s * .2, cy - s * .1], [cx + s * .2, cy - s * .1], [cx, cy], [cx - s * .15, cy + s * .2], [cx + s * .15, cy + s * .2]])
        return [Face(bbox=(x1, y1, x2, y2), det=0.99, emb=emb, lm68=lm, pose=(0.0, 0.0, 0.0), kps5=kps)]

    def objects(self, bgr, conf=0.35):
        h, w = bgr.shape[:2]
        out = [Obj("person", 0.9, (w // 4, h // 6, 3 * w // 4, 5 * h // 6))]
        if bgr.mean() < 110:
            out.append(Obj("bottle", 0.8, (10, 10, w // 3, h // 2)))
        return out

    def poses(self, bgr):
        h, w = bgr.shape[:2]
        c = np.array([w / 2, h / 2])
        kp = [c + [0, -h * .3]] * 5 + [c + [-w * .1, -h * .15], c + [w * .1, -h * .15], c + [-w * .15, 0], c + [w * .15, 0],
              c + [-w * .15, h * .1], c + [w * .15, h * .1], c + [-w * .07, h * .1], c + [w * .07, h * .1],
              c + [-w * .07, h * .3], c + [w * .07, h * .3], c + [-w * .07, h * .45], c + [w * .07, h * .45]]
        return [dict(kp=[list(map(float, k)) for k in kp], cf=[0.9] * 17)]
