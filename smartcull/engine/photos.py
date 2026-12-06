"""Photo analysis (quality, faces, eyes/mouth/pose, objects, embeddings) + the in-memory photo library
(flags, score, duplicates, filter/sort, text / person / object / pose / smile search)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .. import schemas as S
from ..config import SETTINGS
from .media import load_rgb, pil_to_bgr
from .models import Models
from .prompts import expand_query_prompts
from .refs import ref_faces, ref_crop

clip01 = lambda x: float(min(1.0, max(0.0, x)))
frac = lambda L: sum(L) / len(L) if L else 0.0


def lap_var(gray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _d(a, b) -> float:
    return float(np.linalg.norm(a - b))


def ear(p) -> float:   # 6x2 eye landmarks (iBUG order)
    return (_d(p[1], p[5]) + _d(p[2], p[4])) / (2 * _d(p[0], p[3]) + 1e-6)


def mar(p) -> float:   # 8x2 inner-lip landmarks (iBUG 60-67)
    return (_d(p[1], p[7]) + _d(p[2], p[6]) + _d(p[3], p[5])) / (3 * _d(p[0], p[4]) + 1e-6)


def mouth_geom(lm) -> np.ndarray:
    """Mouth shape: roll-aligned, centred, scaled by inter-ocular distance."""
    p = lm[:, :2]
    le, re = p[36:42].mean(0), p[42:48].mean(0)
    iod = np.linalg.norm(re - le) + 1e-6
    a = np.arctan2(re[1] - le[1], re[0] - le[0])
    R = np.array([[np.cos(-a), -np.sin(-a)], [np.sin(-a), np.cos(-a)]])
    m = p[48:68]
    return (((m - m.mean(0)) @ R.T) / iod).reshape(-1).astype("float32")


def mouth_crop(img, lm):
    m = lm[48:68, :2]
    x1, y1 = m.min(0)
    x2, y2 = m.max(0)
    pad = 0.4 * (x2 - x1)
    return img.crop((int(max(0, x1 - pad)), int(max(0, y1 - pad)),
                     int(min(img.width, x2 + pad)), int(min(img.height, y2 + pad))))


# ------------------------------------------------------------------ analysis
def analyze_photo(
    path: Path,
    M: Models,
    index: dict,
    th: dict,
    *,
    preloaded: tuple | None = None,
    img_emb: np.ndarray | None = None,
) -> tuple[dict, dict]:
    img, W, H = preloaded if preloaded is not None else load_rgb(path, index["max_side"])
    rgb = np.asarray(img)
    bgr = pil_to_bgr(img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rec = dict(path=str(path), name=Path(path).name, w=W, h=H, lap=lap_var(gray), mean=float(gray.mean()),
               contrast=float(gray.std()), pct_dark=float((gray < 20).mean()), pct_bright=float((gray > 240).mean()))

    want_faces = bool(index.get("opt_faces", True))
    want_emb = bool(index.get("opt_duplicates", True) or index.get("opt_text_index", True))
    faces, femb = [], []
    sm = dict(emb=[], geom=[], crop=[], yaw=[])
    sm_crops = []
    for f in (M.faces(bgr) if want_faces else []):
        x1, y1, x2, y2 = [max(int(v), 0) for v in f.bbox]
        d = dict(bbox=[x1, y1, x2, y2], size=x2 - x1, det=f.det)
        crop = gray[y1:y2, x1:x2]
        d["lap"] = lap_var(cv2.resize(crop, (128, 128))) if crop.size else 0.0
        if f.lm68 is not None:
            p = f.lm68[:, :2]
            d["ear"] = (ear(p[36:42]) + ear(p[42:48])) / 2
            d["mar"] = mar(p[60:68])
        if f.pose is not None:
            d["pitch"], d["yaw"], d["roll"] = f.pose
        faces.append(d)
        femb.append(f.emb)
        if index.get("photo_extra_features") and f.lm68 is not None and d["size"] >= th["min_face_px"]:
            sm["emb"].append(f.emb)
            sm["geom"].append(mouth_geom(f.lm68))
            sm["yaw"].append(f.pose[1] if f.pose is not None else 0.0)
            sm_crops.append(mouth_crop(img, f.lm68))
    rec["faces"] = faces

    objs, n_people, crops, ccls = {}, 0, [], []
    area = img.size[0] * img.size[1]
    for o in M.objects(bgr, 0.35):
        objs[o.name] = objs.get(o.name, 0) + 1
        if o.name == "person":
            n_people += 1
        else:
            x1, y1, x2, y2 = o.bbox
            if (x2 - x1) * (y2 - y1) > 0.01 * area and len(crops) < 8:
                crops.append(bgr[max(0, y1):y2, max(0, x1):x2])
                ccls.append(o.name)
    rec["objects"], rec["n_people"], rec["crop_cls"] = objs, n_people, ccls
    rec["poses"] = M.poses(bgr) if (want_faces and index.get("photo_extra_features")) else []

    if img_emb is not None:
        final_img_emb = img_emb
    elif want_emb:
        final_img_emb = M.embed_images([img])[0]
    else:
        final_img_emb = np.zeros(0, "float32")

    arrays = dict(
        img=final_img_emb,
        face=np.array(femb, "float32").reshape(-1, 512),
        crop=M.embed_crops(crops) if crops else np.zeros((0, 0), "float32"),
        sm_emb=np.array(sm["emb"], "float32").reshape(-1, 512),
        sm_geom=np.array(sm["geom"], "float32").reshape(-1, 40),
        sm_crop=M.embed_images(sm_crops) if sm_crops else np.zeros((0, 0), "float32"),
        sm_yaw=np.array(sm["yaw"], "float32"),
    )
    return rec, arrays


# ------------------------------------------------------------------ flags + score
def derive(r: dict, TH: dict, quality_enabled: bool = True) -> dict:
    F = [f for f in r["faces"] if f["size"] >= TH["min_face_px"] and "ear" in f]
    big = max((f for f in r["faces"] if f["size"] >= 80), key=lambda f: f["size"], default=None)
    sharp_raw, thr = (big["lap"], TH["blur_face"]) if big else (r["lap"], TH["blur_global"])
    fl = set()
    if quality_enabled:
        if sharp_raw < thr: fl.add("blurry")
        if r["pct_bright"] > TH["bright_pct"] or r["mean"] > TH["bright_mean"]: fl.add("overexposed")
        if r["pct_dark"] > TH["dark_pct"] or r["mean"] < TH["dark_mean"]: fl.add("underexposed")
        if r["contrast"] < TH["low_contrast"]: fl.add("low_contrast")
        if min(r["w"], r["h"]) < TH["min_side"]: fl.add("low_res")

    closed = [f["ear"] < TH["ear_closed"] for f in F]
    opened = [f["mar"] > TH["mar_open"] for f in F]
    away = [abs(f.get("yaw", 0)) > TH["yaw_max"] or abs(f.get("pitch", 0)) > TH["pitch_max"] for f in F]
    people = max(r["n_people"], len(r["faces"]))
    if any(closed): fl.add("closed_eyes")
    if any(opened): fl.add("open_mouth")
    if any(away) or (r["n_people"] > 0 and not r["faces"]): fl.add("not_facing")

    sharp_s = clip01(np.log1p(sharp_raw) / np.log1p(thr * 5))
    exp_pen = max(0, r["pct_dark"] - 0.25) * 2 + max(0, r["pct_bright"] - 0.10) * 3 + abs(r["mean"] - 125) / 125 * 0.3
    exp_s = clip01(1 - exp_pen)
    face_s = (1 - (0.5 * frac(closed) + 0.35 * frac(away) + 0.15 * frac(opened))) if F else (0.6 if r["n_people"] else 1.0)
    score = (100 * (0.40 * sharp_s + 0.25 * exp_s + 0.25 * face_s + 0.10 * clip01(r["contrast"] / 60))
             if quality_enabled else 50.0)

    ref = big or (max(F, key=lambda f: f["size"]) if F else None)
    if not ref: angle = "no_face"
    elif abs(ref.get("yaw", 0)) > TH["yaw_max"]: angle = "side"
    elif abs(ref.get("pitch", 0)) > TH["pitch_max"]: angle = "up_down"
    else: angle = "frontal"
    return dict(score=float(score), flags=fl, people=people, face_angle=angle, sharp=r["lap"], mean=r["mean"],
                q_sharp=sharp_s, q_exposure=exp_s, q_eyes=(1 - frac(closed)) if F else 1.0,
                quality_enabled=quality_enabled,
                min_ear=min((f["ear"] for f in F), default=9.0), max_mar=max((f["mar"] for f in F), default=0.0),
                max_yaw=max((abs(f.get("yaw", 0)) for f in F), default=0.0))


PHOTO_BAD = {"blurry", "closed_eyes", "overexposed", "underexposed", "not_facing"}


def recommend(r: dict) -> tuple[bool, str]:
    """Auto recommendation shown in the review UI (the user can always override)."""
    if not r.get("quality_enabled", True):
        if r["dup_group"] and not r["dup_best"]:
            return False, f"Duplicate of group #{r['dup_group']} - a better shot exists"
        return True, "Quality checks disabled"
    bad = sorted(r["flags"] & PHOTO_BAD)
    if bad:
        return False, "Not recommended: " + ", ".join(b.replace("_", " ") for b in bad)
    if r["dup_group"] and not r["dup_best"]:
        return False, f"Duplicate of group #{r['dup_group']} - a better shot exists"
    if r["score"] < 45:
        return False, "Low overall quality"
    if r["dup_group"]:
        return True, f"Recommended over {max(1, r.get('dup_n', 2) - 1)} similar shots"
    return True, "Sharp and well exposed"


ANGLE_PROMPTS = {"eye_level": "an eye-level photo", "low_angle": "a low-angle shot looking up at the subject",
                 "high_angle": "a high-angle shot looking down at the subject", "top_down": "a bird's-eye view from directly above"}
SIZE_PROMPTS = {"close_up": "a close-up photo", "medium": "a medium shot", "wide": "a wide shot of the whole scene"}
SORTS = {"score": ("score", True), "blur": ("sharp", False), "brightness": ("mean", True), "darkest": ("mean", False),
         "closed_eyes": ("min_ear", False), "open_mouth": ("max_mar", True), "not_facing": ("max_yaw", True)}

# COCO keypoint left<->right swap for mirrored pose matching
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SIGMA_POSE = 0.5


def norm_pose(kp, cf, thr=0.3):
    """Translate to shoulder centre, scale by torso length (or 1.4 x shoulder width if hips not visible)."""
    kp, cf = np.array(kp), np.array(cf)
    vis = cf > thr
    if not (vis[5] and vis[6]) or vis.sum() < 6:
        return None
    sc = (kp[5] + kp[6]) / 2
    scale = np.linalg.norm(sc - (kp[11] + kp[12]) / 2) if (vis[11] and vis[12]) else 1.4 * np.linalg.norm(kp[5] - kp[6])
    if scale < 1e-3:
        return None
    return (kp - sc) / scale, vis


def pose_dist(a, b):
    (pa, va), (pb, vb) = a, b
    m = va & vb
    if m.sum() < 6:
        return None
    w = np.ones(17); w[:5] = 0.5
    d = float((np.linalg.norm(pa - pb, axis=1) * w)[m].sum() / w[m].sum())
    return d + 0.5 * (1 - m.sum() / (va | vb).sum())


def mirrored(n):
    p, v = n
    q = p.copy(); q[:, 0] *= -1
    return q[SWAP], v[SWAP]


def _rank(x):
    return x.argsort().argsort() / max(len(x) - 1, 1)


# ------------------------------------------------------------------ library
class PhotoLibrary:
    def __init__(self, M: Models, th: dict):
        self.M, self.th = M, th
        self.rows: list[dict] = []
        self.by_key: dict[str, dict] = {}
        self.n_dup_groups = 0

    # ---- build (cheap; re-run after threshold changes) ----
    def build(self, items: dict[str, tuple[dict, dict]], th: dict) -> None:
        self.th = th
        self.rows = []
        for k, (meta, _) in items.items():
            if Path(meta["path"]).exists():
                self.rows.append(dict(key=k, path=meta["path"], name=meta.get("name", Path(meta["path"]).name), rec=meta,
                                      dup_group=None, dup_best=True,
                                      **derive(meta, th, bool(SETTINGS.index.get("opt_quality", True)))))
        self.by_key = {r["key"]: r for r in self.rows}
        self.arr = {r["key"]: items[r["key"]][1] for r in self.rows}
        if not self.rows:
            self.n_dup_groups = 0
            return
        idx = SETTINGS.index
        self.emb_ok = bool(idx.get("opt_duplicates", True) or idx.get("opt_text_index", True))
        self.keys = [r["key"] for r in self.rows]
        if self.emb_ok and all(len(self.arr[k]["img"]) > 0 for k in self.keys):
            self.img = np.stack([self.arr[k]["img"] for k in self.keys]).astype("float32")
            for r, a, s in zip(self.rows, self._zero_shot(self.img, ANGLE_PROMPTS), self._zero_shot(self.img, SIZE_PROMPTS)):
                r["cam_angle"], r["shot_size"] = a, s
        else:
            self.img = np.zeros((0, 0), "float32")
            for r in self.rows:
                r["cam_angle"], r["shot_size"] = "", ""
        fv, fk, cv_, ck, ccls = [], [], [], [], []
        sk, sE, sG, sC, sY, pose_db = [], [], [], [], [], []
        for r in self.rows:
            k, a = r["key"], self.arr[r["key"]]
            fv += list(a["face"]); fk += [k] * len(a["face"])
            for v, c in zip(a["crop"], r["rec"].get("crop_cls", [])):
                cv_.append(v); ck.append(k); ccls.append(c)
            if len(a["sm_emb"]):
                sk += [k] * len(a["sm_emb"]); sE.append(a["sm_emb"]); sG.append(a["sm_geom"]); sC.append(a["sm_crop"]); sY.append(a["sm_yaw"])
            for p in r["rec"].get("poses", []):
                n = norm_pose(p["kp"], p["cf"])
                if n:
                    pose_db.append((k, n))
        self.face_v, self.face_k = np.array(fv, "float32").reshape(-1, 512), fk
        self.crop_v = np.stack(cv_).astype("float32") if cv_ else np.zeros((0, 0), "float32")
        self.crop_k, self.crop_cls = ck, ccls
        cat = lambda L, shape: np.concatenate(L) if L else np.zeros(shape, "float32")
        self.sm = dict(keys=sk, emb=cat(sE, (0, 512)), geom=cat(sG, (0, 40)), crop=cat(sC, (0, 0)), yaw=cat(sY, (0,)))
        self.pose_db = pose_db
        self.n_dup_groups = 0
        if self.emb_ok and len(self.img) and idx.get("opt_duplicates", True):
            self._mark_duplicates()

    def _zero_shot(self, vecs, prompts):
        names = list(prompts)
        T = self.M.embed_text(list(prompts.values()))
        return [names[i] for i in (vecs @ T.T).argmax(1)]

    def _mark_duplicates(self) -> None:
        keys = self.keys
        parent = {k: k for k in keys}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a in range(0, len(keys), 512):                     # chunked: no N x N matrix in memory
            sims = self.img[a:a + 512] @ self.img.T
            for i, row in enumerate(sims):
                k = keys[a + i]
                for j in np.flatnonzero(row >= self.th["dup_sim"]):
                    if keys[j] != k:
                        parent[find(keys[j])] = find(k)
        groups: dict[str, list] = {}
        for r in self.rows:
            groups.setdefault(find(r["key"]), []).append(r)
        gid = 0
        for g in groups.values():
            if len(g) < 2:
                continue
            gid += 1
            g.sort(key=lambda r: -r["score"])
            for n, r in enumerate(g):
                r["dup_group"], r["dup_best"] = gid, n == 0
        for g in groups.values():
            for r in g:
                r["dup_n"] = len(g)
        self.n_dup_groups = gid

    # ---- items ----
    @staticmethod
    def item(r: dict, sim: float | None = None, match: float | None = None) -> S.PhotoItem:
        reco, why = recommend(r)
        if match is None and sim is not None:
            match = max(0.0, min(1.0, sim))
        return S.PhotoItem(recommended=reco, reason=why, match=None if match is None else round(match, 4),
                           q_sharp=round(r.get("q_sharp", 0.7), 3), q_exposure=round(r.get("q_exposure", 0.7), 3),
                           q_eyes=round(r.get("q_eyes", 1.0), 3),key=r["key"], name=r["name"], path=r["path"], w=r["rec"]["w"], h=r["rec"]["h"],
                           score=round(r["score"], 1), flags=sorted(r["flags"]), people=r["people"],
                           face_angle=r["face_angle"], cam_angle=r.get("cam_angle", ""), shot_size=r.get("shot_size", ""),
                           sharp=round(r["sharp"], 1), mean=round(r["mean"], 1), dup_group=r["dup_group"],
                           dup_best=r["dup_best"], sim=None if sim is None else round(sim, 4))

    def detail(self, key: str) -> S.PhotoDetail:
        r = self.by_key[key]
        base = self.item(r).model_dump()
        group = [self.item(o) for o in self.rows if r["dup_group"] and o["dup_group"] == r["dup_group"] and o["key"] != key]
        return S.PhotoDetail(**base, objects=r["rec"]["objects"], n_faces=len(r["rec"]["faces"]),
                             min_ear=round(r["min_ear"], 3), max_mar=round(r["max_mar"], 3),
                             max_yaw=round(r["max_yaw"], 1), group=group)

    # ---- filter / sort ----
    @staticmethod
    def matches(r: dict, f: S.PhotoFilter) -> bool:
        fl = r["flags"]
        if f.has and not set(f.has) <= fl: return False
        if f.lacks and set(f.lacks) & fl: return False
        if f.people_min is not None and r["people"] < f.people_min: return False
        if f.people_max is not None and r["people"] > f.people_max: return False
        if f.face_angle and r["face_angle"] != f.face_angle: return False
        if f.cam_angle and r.get("cam_angle") != f.cam_angle: return False
        if f.shot_size and r.get("shot_size") != f.shot_size: return False
        if f.obj and f.obj not in r["rec"]["objects"]: return False
        if f.min_score is not None and r["score"] < f.min_score: return False
        if f.brightness_min is not None and r["mean"] < f.brightness_min: return False
        if f.brightness_max is not None and r["mean"] > f.brightness_max: return False
        if f.dedupe_best and not r["dup_best"]: return False
        return True

    def select(self, f: S.PhotoFilter) -> list[dict]:
        out = [r for r in self.rows if self.matches(r, f)]
        field, desc = SORTS.get(f.sort_by, SORTS["score"])
        return sorted(out, key=lambda r: r[field], reverse=desc)

    # ---- search ----
    def _ranked(self, pairs, top_k, f: S.PhotoFilter | None, conv=None) -> list[S.PhotoItem]:
        best: dict[str, float] = {}
        for k, s in pairs:
            best[k] = max(s, best.get(k, -1.0))
        out = []
        for k, s in sorted(best.items(), key=lambda x: -x[1]):
            r = self.by_key.get(k)
            if r is not None and (f is None or self.matches(r, f)):
                out.append(self.item(r, s, None if conv is None else conv(s)))
            if len(out) >= top_k:
                break
        return out

    def search_text(self, query: str, top_k: int, f=None) -> list[S.PhotoItem]:
        if not self.rows:
            return []
        if not SETTINGS.index.get("opt_text_index", True):
            raise RuntimeError("The text-search index was disabled for this analysis. Enable it on the Import screen and analyse again.")
        prompts = expand_query_prompts(query) or [query]
        q = self.M.embed_text(prompts).mean(0)
        q /= np.linalg.norm(q) + 1e-9
        sims = self.img @ q
        return self._ranked(zip(self.keys, sims.tolist()), top_k, f, conv=lambda s: float(self.M.calibrate(s)))

    def search_person(self, ref: str, thr: float | None, top_k: int, f=None) -> list[S.PhotoItem]:
        q = ref_faces(ref, self.M, self.th["min_face_px"], mirror=False)[0].emb
        thr = thr or self.th["person_sim"]
        if not len(self.face_v):
            return []
        sims = self.face_v @ q
        return self._ranked([(k, float(s)) for k, s in zip(self.face_k, sims) if s >= thr], top_k, f)

    def search_object(self, ref: str, index: int, crop_box, top_k: int, f=None) -> list[S.PhotoItem]:
        crop, _ = ref_crop(ref, self.M, index, crop_box)
        pairs = []
        if len(self.crop_v):
            q = self.M.embed_crops([crop])[0]
            pairs += list(zip(self.crop_k, (self.crop_v @ q).tolist()))
        if len(self.img):
            from PIL import Image
            qi = self.M.embed_images([Image.fromarray(crop[:, :, ::-1])])[0]       # whole-photo match too
            pairs += list(zip(self.keys, (self.img @ qi).tolist()))
        return self._ranked(pairs, top_k, f)

    def search_pose(self, ref: str, mirror: bool, top_k: int, f=None) -> list[S.PhotoItem]:
        img, _, _ = load_rgb(ref)
        refs = [n for n in (norm_pose(p["kp"], p["cf"]) for p in self.M.poses(pil_to_bgr(img))) if n]
        if not refs:
            raise ValueError("No usable person/pose found in reference photo")
        ref_n = max(refs, key=lambda n: n[1].sum())
        variants = [ref_n] + ([mirrored(ref_n)] if mirror else [])
        pairs = []
        for k, n in self.pose_db:
            ds = [d for d in (pose_dist(v, n) for v in variants) if d is not None]
            if ds:
                pairs.append((k, float(np.exp(-min(ds) / SIGMA_POSE))))
        return self._ranked(pairs, top_k, f)

    def search_smile(self, ref: str, thr: float | None, max_yaw: float, top_k: int, f=None) -> list[S.PhotoItem]:
        """Same person (ArcFace) + similar smile (mouth shape rank + mouth-crop embedding rank)."""
        from PIL import Image
        img, _, _ = load_rgb(ref)
        bgr = pil_to_bgr(img)
        faces = [x for x in self.M.faces(bgr) if x.lm68 is not None and (x.bbox[2] - x.bbox[0]) >= self.th["min_face_px"]]
        if not faces:
            raise ValueError("No usable face in reference photo")
        big = max(faces, key=lambda x: x.bbox[2] - x.bbox[0])
        geom, crop = mouth_geom(big.lm68), self.M.embed_images([mouth_crop(img, big.lm68)])[0]
        sm = self.sm
        if not len(sm["keys"]):
            return []
        ok = (sm["emb"] @ big.emb >= (thr or self.th["person_sim"])) & (np.abs(sm["yaw"]) <= max_yaw)
        rp = str(Path(ref))
        ok &= np.array([self.by_key[k]["path"] != rp for k in sm["keys"]], dtype=bool)
        idx = np.flatnonzero(ok)
        if not len(idx):
            return []
        gd = np.linalg.norm(sm["geom"][idx] - geom, axis=1)
        cs = sm["crop"][idx] @ crop
        score = 1 - (_rank(gd) + _rank(-cs)) / 2
        return self._ranked([(sm["keys"][i], float(s)) for i, s in zip(idx, score)], top_k, f)
