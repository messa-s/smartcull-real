"""Video analysis (sampled frames: quality, stability, faces, people crops, objects, embeddings) and the
in-memory video library (quality flags/score, usable segments, similar clips, moment/person/together/object search)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import schemas as S
from ..config import SETTINGS
from .media import resize_w
from .models import Models
from .prompts import expand_query_prompts, is_person_query
from .refs import ref_faces, ref_people, ref_crop
from .segments import build_segments, merge_hits

clip01 = lambda x: float(min(1.0, max(0.0, x)))
NOISE_PROMPTS = ["dkkdkdkd", "qwxzv plorb", "asdf jkl qwerty", "zzzz xqj vvk", "mnbvc xlkj hgfd"]


def _small_gray(f, w=160):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (w, max(8, int(w * g.shape[0] / g.shape[1])))).astype(np.float32)


def _shift(a, b):
    """Global translation between two consecutive frames, as a fraction of frame width."""
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    return float(dx / a.shape[1]), float(dy / a.shape[1])


def _face_yaw(kps) -> float:
    """Cheap head-turn estimate from the 5 detector keypoints: nose offset / eye distance (0 = frontal)."""
    if kps is None:
        return 0.0
    eye_mid = (kps[0, 0] + kps[1, 0]) / 2.0
    return float((kps[2, 0] - eye_mid) / (abs(kps[1, 0] - kps[0, 0]) + 1e-6))


# ------------------------------------------------------------------ analysis
def analyze_video(path: Path, M: Models, index: dict, tick=None, cancelled=lambda: False) -> tuple[dict, dict]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / float(index["video_sample_fps"]))))
    names = M.class_names
    want_faces = bool(index.get("opt_faces", True))
    want_frame_emb = bool(index.get("opt_duplicates", True) or index.get("opt_text_index", True))
    want_crops = bool(index.get("opt_text_index", True))

    q = {k: [] for k in ("t", "lap", "mean", "contrast", "pdark", "pbright", "motion", "dx", "dy", "npeople")}
    face = {k: [] for k in ("emb", "t", "sz", "blur", "yaw")}
    pc_t, pc_box, ob = [], [], {k: [] for k in ("t", "cls", "side", "box")}
    frame_pils, frame_idx_pending = [], 0
    pc_pils, ob_crops = [], []
    out = dict(s_emb=[], pc_emb=[], ob_emb=[])

    def flush():
        if frame_pils:
            out["s_emb"].append(M.embed_images(frame_pils))
            frame_pils.clear()
        if pc_pils:
            out["pc_emb"].append(M.embed_images(pc_pils))
            pc_pils.clear()
        if ob_crops:
            out["ob_emb"].append(M.embed_crops(ob_crops))
            ob_crops.clear()

    idx = 0
    while cap.grab():
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                t = idx / fps
                frame = resize_w(frame, int(index["video_max_width"]))
                H, W = frame.shape[:2]
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                q["t"].append(t); q["lap"].append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
                q["mean"].append(float(g.mean())); q["contrast"].append(float(g.std()))
                q["pdark"].append(float((g < 20).mean())); q["pbright"].append(float((g > 240).mean()))
                dx = dy = 0.0
                ok2, nxt = cap.read()                      # next native frame -> camera shake at native rate
                if ok2:
                    idx += 1
                    dx, dy = _shift(_small_gray(frame), _small_gray(nxt))
                q["dx"].append(dx); q["dy"].append(dy); q["motion"].append(float(np.hypot(dx, dy)))

                if want_frame_emb:
                    frame_pils.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                for f in (M.faces(frame) if want_faces else []):
                    if f.det < 0.5:
                        continue
                    x1, y1 = max(int(f.bbox[0]), 0), max(int(f.bbox[1]), 0)
                    x2, y2 = min(int(f.bbox[2]), W), min(int(f.bbox[3]), H)
                    side = min(x2 - x1, y2 - y1)
                    if side < 24:
                        continue
                    gg = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                    face["emb"].append(f.emb); face["t"].append(t); face["sz"].append(side)
                    face["blur"].append(float(cv2.Laplacian(cv2.resize(gg, (64, 64)), cv2.CV_64F).var()))
                    face["yaw"].append(_face_yaw(f.kps5))
                npeople = 0
                for o in M.objects(frame, 0.35):
                    x1, y1, x2, y2 = o.bbox
                    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
                    if o.name == "person":
                        npeople += 1
                        bw, bh = x2 - x1, y2 - y1
                        px1, py1 = max(0, int(x1 - bw * .08)), max(0, int(y1 - bh * .08))
                        px2, py2 = min(W, int(x2 + bw * .08)), min(H, int(y2 + bh * .08))
                        if want_crops and px2 > px1 and py2 > py1:
                            pc_pils.append(Image.fromarray(cv2.cvtColor(frame[py1:py2, px1:px2], cv2.COLOR_BGR2RGB)))
                            pc_t.append(t); pc_box.append([px1 / W, py1 / H, px2 / W, py2 / H])
                    elif min(x2 - x1, y2 - y1) >= 32:
                        ob_crops.append(frame[y1:y2, x1:x2]); ob["t"].append(t)
                        ob["cls"].append(names.index(o.name) if o.name in names else -1)
                        ob["side"].append(min(x2 - x1, y2 - y1)); ob["box"].append([x1 / W, y1 / H, x2 / W, y2 / H])
                q["npeople"].append(npeople)
                if len(frame_pils) >= 16:
                    flush()
                if cancelled():
                    break
        idx += 1
        if tick and idx % 30 == 0:
            tick(idx, total)
    cap.release()
    flush()
    cat = lambda L: np.concatenate(L).astype("float32") if L else np.zeros((0, 0), "float32")
    f32 = lambda L, shape=None: np.array(L, "float32").reshape(shape) if shape else np.array(L, "float32")
    meta = dict(path=str(path), name=Path(path).name, fps=float(fps), duration=float(total / fps),
                w=W0, h=H0, names=names, n_samples=len(q["t"]), sample_fps=float(index["video_sample_fps"]))
    arrays = dict(
        s_t=f32(q["t"]), s_lap=f32(q["lap"]), s_mean=f32(q["mean"]), s_contrast=f32(q["contrast"]),
        s_pdark=f32(q["pdark"]), s_pbright=f32(q["pbright"]), s_motion=f32(q["motion"]),
        s_dx=f32(q["dx"]), s_dy=f32(q["dy"]), s_npeople=np.array(q["npeople"], "int32"),
        s_emb=cat(out["s_emb"]),
        face_emb=np.array(face["emb"], "float32").reshape(-1, 512), face_t=f32(face["t"]), face_sz=f32(face["sz"]),
        face_blur=f32(face["blur"]), face_yaw=f32(face["yaw"]),
        pc_emb=cat(out["pc_emb"]), pc_t=f32(pc_t), pc_box=f32(pc_box, (-1, 4)),
        ob_emb=cat(out["ob_emb"]), ob_t=f32(ob["t"]), ob_cls=np.array(ob["cls"], "int32"),
        ob_side=f32(ob["side"]), ob_box=f32(ob["box"], (-1, 4)))
    return meta, arrays


# ------------------------------------------------------------------ quality
def derive_video(meta: dict, a: dict, th: dict, quality_enabled: bool = True) -> dict:
    t, n = a["s_t"], len(a["s_t"])
    dur = meta["duration"]
    if n == 0:
        if not quality_enabled:
            spans = [S.Span(start=0.0, end=round(dur, 2), state="usable")] if dur > 0 else []
            segments = [S.Segment(start=0.0, end=round(dur, 2))] if dur > 0 else []
            return dict(score=50.0, flags=set(), stability=1.0, sharp=0.0, mean=0.0, unusable_fraction=0.0,
                        segments=segments, n_people_max=0, motion=0.0, usable=np.ones(0, bool), spans=spans,
                        q_sharp=0.0, q_exposure=0.0, quality_enabled=False)
        return dict(score=0.0, flags={"mostly_unusable"}, stability=0.0, sharp=0.0, mean=0.0, unusable_fraction=1.0,
                    segments=[], n_people_max=0, motion=0.0, usable=np.zeros(0, bool), spans=[], q_sharp=0.0, q_exposure=0.0,
                    quality_enabled=True)
    lap, mean, mo = a["s_lap"], a["s_mean"], a["s_motion"]
    if not quality_enabled:
        med_lap, med_mean, med_mo = float(np.median(lap)), float(np.median(mean)), float(np.median(mo))
        spans = [S.Span(start=0.0, end=round(dur, 2), state="usable")]
        segments = [S.Segment(start=0.0, end=round(dur, 2))] if dur > 0 else []
        sharp_s = clip01(np.log1p(med_lap) / np.log1p(th["v_blur"] * 5))
        exp_s = clip01(1 - (max(0, float(np.median(a["s_pdark"])) - 0.25) * 2
                            + max(0, float(np.median(a["s_pbright"])) - 0.10) * 3
                            + abs(med_mean - 125) / 125 * 0.3))
        return dict(score=50.0, flags=set(), stability=clip01(1 - med_mo / (2 * th["v_shaky"])),
                    sharp=med_lap, mean=med_mean, spans=spans, q_sharp=sharp_s, q_exposure=exp_s,
                    unusable_fraction=0.0, segments=segments, motion=med_mo, usable=np.ones(n, bool),
                    n_people_max=int(a["s_npeople"].max()) if len(a["s_npeople"]) else 0,
                    quality_enabled=False)
    unusable = (mean < th["v_black_mean"]) | (mean > th["v_white_mean"]) | (a["s_contrast"] < 8) | (lap < th["v_blur_unusable"])
    good = ~(unusable | (mo > th["v_shaky"]) | (lap < th["v_blur"]))
    dt = float(np.median(np.diff(t))) if n > 1 else 1.0 / max(meta.get("sample_fps", 1.0), 0.1)
    segs, start = [], None
    for i in range(n + 1):
        if i < n and good[i]:
            start = i if start is None else start
        elif start is not None:
            s, e = float(t[start]), min(dur, float(t[i - 1]) + dt)
            if e - s >= th["v_min_segment"]:
                segs.append(S.Segment(start=round(s, 2), end=round(e, 2)))
            start = None
    state = np.where(unusable | (lap < th["v_blur"]), "blurred", np.where(mo > th["v_shaky"], "shaky", "usable"))
    spans, run = [], 0
    for i in range(1, n + 1):
        if i == n or state[i] != state[run]:
            spans.append(S.Span(start=0.0 if run == 0 else round(float(t[run]), 2),
                                end=round(dur if i == n else float(t[i]), 2), state=str(state[run])))
            run = i
    med_lap, med_mean, med_mo = float(np.median(lap)), float(np.median(mean)), float(np.median(mo))
    pdark, pbright = float(np.median(a["s_pdark"])), float(np.median(a["s_pbright"]))
    fl = set()
    if med_lap < th["v_blur"]: fl.add("blurry")
    if med_mo > th["v_shaky"]: fl.add("shaky")
    if pbright > th["bright_pct"] or med_mean > th["bright_mean"]: fl.add("overexposed")
    if pdark > th["dark_pct"] or med_mean < th["dark_mean"]: fl.add("underexposed")
    if float(unusable.mean()) > th["v_unusable_frac"]: fl.add("mostly_unusable")
    if dur < th["v_min_duration"]: fl.add("too_short")
    stab = clip01(1 - med_mo / (2 * th["v_shaky"]))
    sharp_s = clip01(np.log1p(med_lap) / np.log1p(th["v_blur"] * 5))
    exp_s = clip01(1 - (max(0, pdark - 0.25) * 2 + max(0, pbright - 0.10) * 3 + abs(med_mean - 125) / 125 * 0.3))
    usable_frac = 1 - float(unusable.mean())
    score = 100 * (0.35 * sharp_s + 0.20 * exp_s + 0.30 * stab + 0.15 * usable_frac)
    return dict(score=float(score), flags=fl, stability=stab, sharp=med_lap, mean=med_mean, spans=spans,
                q_sharp=sharp_s, q_exposure=exp_s,
                unusable_fraction=float(unusable.mean()), segments=segs, motion=med_mo, usable=good,
                n_people_max=int(a["s_npeople"].max()) if len(a["s_npeople"]) else 0, quality_enabled=True)


VIDEO_BAD = {"blurry", "shaky", "mostly_unusable", "too_short", "underexposed"}


def recommend(r: dict) -> tuple[bool, str]:
    if not r.get("quality_enabled", True):
        if r["dup_group"] and not r["dup_best"]:
            return False, f"Similar to a better clip (group #{r['dup_group']})"
        return True, "Quality checks disabled"
    bad = sorted(r["flags"] & VIDEO_BAD)
    if bad:
        return False, "Not recommended: " + ", ".join(b.replace("_", " ") for b in bad)
    if r["dup_group"] and not r["dup_best"]:
        return False, f"Similar to a better clip (group #{r['dup_group']})"
    if r["score"] < 45:
        return False, "Low overall quality"
    return True, "Steady, sharp and well exposed"


SORTS = {"score": ("score", True), "duration": ("duration", True), "shaky": ("motion", True),
         "blur": ("sharp", False), "brightness": ("mean", True), "darkest": ("mean", False)}


# ------------------------------------------------------------------ library
class VideoLibrary:
    def __init__(self, M: Models, th: dict):
        self.M, self.th = M, th
        self.rows: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.n_dup_groups = 0

    def build(self, items: dict[str, tuple[dict, dict]], th: dict) -> None:
        self.th = th
        self.rows = []
        for k, (meta, a) in items.items():
            if Path(meta["path"]).exists():
                self.rows.append(dict(id=k, path=meta["path"], name=meta["name"], rec=meta, a=a, duration=meta["duration"],
                                      dup_group=None, dup_best=True,
                                      **derive_video(meta, a, th, bool(SETTINGS.index.get("opt_quality", True)))))
        self.by_id = {r["id"]: r for r in self.rows}
        self._group_similar()

    def _mean_emb(self, r):
        e = r["a"]["s_emb"]
        if not len(e):
            return None
        m = e.mean(0)
        return m / (np.linalg.norm(m) + 1e-9)

    def _group_similar(self) -> None:
        """Visual similarity between clips: mean frame embedding; recommend the best clip of each group."""
        embs = [(r, self._mean_emb(r)) for r in self.rows]
        embs = [(r, e) for r, e in embs if e is not None]
        parent = {r["id"]: r["id"] for r, _ in embs}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        if len(embs) >= 2:
            mat = np.stack([e for _, e in embs]).astype("float32")
            sims = mat @ mat.T
            thr = self.th["v_dup_sim"]
            rows_i, cols_j = np.where(np.triu(sims >= thr, k=1))
            for i, j in zip(rows_i.tolist(), cols_j.tolist()):
                parent[find(embs[j][0]["id"])] = find(embs[i][0]["id"])
        groups: dict[str, list] = {}
        for r, _ in embs:
            groups.setdefault(find(r["id"]), []).append(r)
        gid = 0
        for g in groups.values():
            if len(g) < 2:
                continue
            gid += 1
            g.sort(key=lambda r: -r["score"])
            for n, r in enumerate(g):
                r["dup_group"], r["dup_best"] = gid, n == 0
        self.n_dup_groups = gid

    @staticmethod
    def item(r: dict) -> S.VideoItem:
        m = r["rec"]
        reco, why = recommend(r)
        return S.VideoItem(recommended=reco, reason=why, q_sharp=round(r.get("q_sharp", 0.7), 3),
                           q_exposure=round(r.get("q_exposure", 0.7), 3), id=r["id"], name=r["name"], path=r["path"], duration=round(m["duration"], 2), fps=round(m["fps"], 2),
                           w=m["w"], h=m["h"], score=round(r["score"], 1), flags=sorted(r["flags"]),
                           stability=round(r["stability"], 3), sharp=round(r["sharp"], 1), mean=round(r["mean"], 1),
                           unusable_fraction=round(r["unusable_fraction"], 3), n_people_max=r["n_people_max"],
                           dup_group=r["dup_group"], dup_best=r["dup_best"], segments=r["segments"])

    def detail(self, vid: str) -> S.VideoDetail:
        r = self.by_id[vid]
        a = r["a"]
        tl = dict(t=a["s_t"].round(2).tolist(), sharp=a["s_lap"].round(1).tolist(), mean=a["s_mean"].round(1).tolist(),
                  motion=a["s_motion"].round(4).tolist(), usable=r["usable"].astype(float).tolist())
        me, similar = self._mean_emb(r), []
        if me is not None:
            cand = [(float(me @ e), o) for o in self.rows if o["id"] != vid and (e := self._mean_emb(o)) is not None]
            similar = [self.item(o) for s, o in sorted(cand, key=lambda x: -x[0])[:3] if s >= 0.8]
        return S.VideoDetail(**self.item(r).model_dump(), spans=r.get("spans", []), timeline=tl, similar=similar)

    def select(self, f: S.VideoFilter) -> list[dict]:
        out = []
        for r in self.rows:
            if f.has and not set(f.has) <= r["flags"]: continue
            if f.lacks and set(f.lacks) & r["flags"]: continue
            if f.min_score is not None and r["score"] < f.min_score: continue
            if f.min_duration is not None and r["duration"] < f.min_duration: continue
            if f.dedupe_best and not r["dup_best"]: continue
            out.append(r)
        field, desc = SORTS.get(f.sort_by, SORTS["score"])
        return sorted(out, key=lambda r: r[field], reverse=desc)

    def _scope(self, ids):
        return [r for r in self.rows if not ids or r["id"] in ids]

    @staticmethod
    def _clip(r, c: dict, **kw) -> S.Clip:
        return S.Clip(video_id=r["id"], video=r["name"], start=round(c["start"], 2), end=round(c["end"], 2),
                      peak_t=round(c["best_t"], 2), score=round(c["score"], 4), hits=c["hits"], **kw)

    # ---- text -> moment retrieval (SigLIP, calibrated probabilities) ----
    def _probs(self, prompts, embs):
        if not len(embs):
            return np.zeros(0)
        text_embs = self.M.embed_text(prompts)
        return self.M.calibrate(embs @ text_embs.T).max(axis=1)

    def noise_floor(self, margin: float = 1.75) -> dict:
        embs = [r["a"]["s_emb"] for r in self.rows if len(r["a"]["s_emb"])] + [r["a"]["pc_emb"] for r in self.rows if len(r["a"]["pc_emb"])]
        if not embs:
            return dict(floor=None, peaks={})
        allv = np.concatenate(embs)
        peaks = {p: float(self._probs([p], allv).max()) for p in NOISE_PROMPTS}
        return dict(floor=round(max(peaks.values()) * margin, 3), peaks=peaks)

    def search_moment(self, r: S.MomentReq) -> S.ClipSearchResponse:
        prompts = r.prompts or expand_query_prompts(r.query) or [r.query]
        rows = self._scope(r.videos)
        info = dict(prompts=prompts)
        probs, any_crop, best = {}, False, 0.0
        for v in rows:
            pf, pcrop = self._probs(prompts, v["a"]["s_emb"]), self._probs(prompts, v["a"]["pc_emb"])
            probs[v["id"]] = (pf, pcrop)
            best = max(best, float(pf.max()) if len(pf) else 0.0, float(pcrop.max()) if len(pcrop) else 0.0)
            any_crop |= len(pcrop) > 0
        info["best_probability"] = round(best, 4)
        if best < r.floor:
            return S.ClipSearchResponse(clips=[], info=info)
        person_q = is_person_query(r.query) and any_crop
        gate = r.require_person_for_person_query and person_q
        excl = r.exclusive and person_q
        if r.exclusive and not person_q:
            info["note"] = "exclusive only applies to person queries on videos with person crops; ignored"
        clips = []
        for v in rows:
            a = v["a"]
            pf, pcrop = probs[v["id"]]
            by_ts: dict[float, dict] = {}
            for ts, p in zip(a["s_t"].tolist(), pf.tolist()):
                by_ts[ts] = {"timestamp": ts, "score": float(p), "source": "frame", "crops": [], "has_person": False}
            for ts, p, bx in zip(a["pc_t"].tolist(), pcrop.tolist(), a["pc_box"].tolist()):
                e = by_ts.setdefault(ts, {"timestamp": ts, "score": 0.0, "source": "frame", "crops": [], "has_person": False})
                s = float(p) * r.crop_weight
                e["has_person"] = True
                e["crops"].append((s, bx))
                if s > e["score"]:
                    e["score"], e["source"] = s, "person_crop"
            for sg in build_segments(list(by_ts.values()), floor=r.floor, k_std=r.k_std, merge_gap=r.merge_gap,
                                     pad_sec=r.pad_sec, extend_ratio=r.extend_ratio, require_person=gate, exclusive=excl,
                                     exclusive_ratio=r.exclusive_ratio, min_hits=r.min_hits):
                clips.append(S.Clip(video_id=v["id"], video=v["name"], start=sg["start"], end=sg["end"],
                                    peak_t=sg["peak_timestamp"], score=sg["peak_score"], hits=sg["n_hits"],
                                    tier="strong" if sg["peak_score"] >= r.strong else "weak", matched_by=sg["matched_by"],
                                    boxes=[S.Box(**b) for b in sg["boxes"]]))
        clips.sort(key=lambda c: -c.score)
        return S.ClipSearchResponse(clips=clips, info=info)

    # ---- face search ----
    def _face_scores(self, a: dict, Q: np.ndarray, thr: float) -> np.ndarray:
        emb = a["face_emb"]
        if not len(emb):
            return np.zeros(0, "float32")
        th = self.th
        ok = (a["face_sz"] >= th["v_min_face_px"]) & (a["face_blur"] >= th["v_face_blur_min"]) & (np.abs(a["face_yaw"]) <= th["v_face_yaw_max"])
        m = (emb @ Q.T).max(1)
        return np.where(ok & (m >= thr), m, -1.0).astype("float32")

    def search_person(self, r: S.PersonVideoReq) -> S.ClipSearchResponse:
        Q = np.ascontiguousarray(np.array([f.emb for p in r.photos for f in ref_faces(p, self.M, self.th["v_min_face_px"])], "float32"))
        vids = [v for v in self._scope(r.videos) if len(v["a"]["face_emb"])]
        best0 = {v["id"]: self._face_scores(v["a"], Q, r.thr_low) for v in vids}
        Qx, n_seeds = Q, 0
        if r.expand:
            cand = [(float(b[i]), v, int(i)) for v in vids for b in [best0[v["id"]]] for i in np.flatnonzero(b >= r.expand_min)]
            cand.sort(key=lambda x: -x[0])
            seeds, used = [], []
            for sc, v, i in cand:
                t0 = float(v["a"]["face_t"][i])
                if any(v["id"] == u and abs(t0 - ut) < 4.0 for u, ut in used):
                    continue
                seeds.append(v["a"]["face_emb"][i]); used.append((v["id"], t0))
                if len(seeds) >= r.expand_seeds:
                    break
            if seeds:
                Qx = np.ascontiguousarray(np.vstack([Q, np.array(seeds, "float32")]))
            n_seeds = len(seeds)
        clips = []
        for v in vids:
            a = v["a"]
            b1 = self._face_scores(a, Qx, r.thr_low) if r.expand else best0[v["id"]]
            ids = np.flatnonzero(b1 >= r.thr_low)
            for c in merge_hits(a["face_t"][ids], b1[ids], v["duration"], r.gap, r.pad, r.min_hits,
                                anchor=best0[v["id"]][ids], min_anchor=r.thr_high):
                clips.append(self._clip(v, c, matched_by=["face"]))
        clips.sort(key=lambda c: -c.score)
        return S.ClipSearchResponse(clips=clips, info=dict(query_vectors=len(Q), expansion_seeds=n_seeds))

    def search_together(self, r: S.TogetherReq) -> S.ClipSearchResponse:
        people = [p for ph in r.photos for p in ref_people(ph, self.M, self.th["v_min_face_px"])]
        if len(people) < 2:
            raise ValueError("Need at least 2 usable faces in the query photo(s).")
        P = np.ascontiguousarray(np.array([p["emb"] for p in people], "float32"))
        need = len(P) if r.min_people is None else min(r.min_people, len(P))
        clips = []
        for v in self._scope(r.videos):
            a = v["a"]
            t = a["face_t"]
            if not len(t):
                continue
            Sc = np.stack([self._face_scores(a, P[k:k + 1], r.thr_low) for k in range(len(P))])
            hit_any = (Sc >= r.thr_low).any(axis=0)
            if not hit_any.any():
                continue
            grid = np.unique(t[hit_any])
            pres = np.full((len(P), len(grid)), -1.0, np.float32)
            for k in range(len(P)):
                m = Sc[k] >= r.thr_low
                if not m.any():
                    continue
                order = np.argsort(t[m])
                tk, sk = t[m][order], Sc[k][m][order]
                lo = np.searchsorted(tk, grid - r.window - 1e-3, side="left")
                hi = np.searchsorted(tk, grid + r.window + 1e-3, side="right")
                for g in range(len(grid)):
                    if hi[g] > lo[g]:
                        pres[k, g] = sk[lo[g]:hi[g]].max()
            score = np.sort(pres, axis=0)[::-1][need - 1]
            keep = score >= r.thr_low
            if not keep.any():
                continue
            for c in merge_hits(grid[keep], score[keep], v["duration"], r.gap, r.pad, r.min_hits,
                                anchor=score[keep], min_anchor=r.thr_high):
                clips.append(self._clip(v, c, matched_by=["faces_together"]))
        clips.sort(key=lambda c: -c.score)
        return S.ClipSearchResponse(clips=clips, info=dict(people=len(P), need=need))

    # ---- object search (YOLO class + DINOv2 instance match) ----
    def _obj_scores(self, v: dict, Q, qcls, thr, class_filter) -> np.ndarray:
        a = v["a"]
        emb = a["ob_emb"]
        if not len(emb):
            return np.zeros(0, "float32")
        S_ = emb @ Q.T
        best = np.full(len(emb), -1.0, "float32")
        ok = a["ob_side"] >= self.th["v_min_obj_px"]
        for j in range(Q.shape[0]):
            keep = ok & (S_[:, j] >= thr)
            if class_filter and qcls[j] >= 0:
                keep &= a["ob_cls"] == qcls[j]
            best = np.where(keep, np.maximum(best, S_[:, j]), best)
        return best

    def search_object(self, r: S.ObjectVideoReq) -> S.ClipSearchResponse:
        crops, classes = [], []
        for p in r.photos:
            c, name = ref_crop(p, self.M, r.object_index, r.crop_box)
            crops.append(c)
            classes.append(self.M.class_names.index(name) if name in self.M.class_names else -1)
        Q, qcls = self.M.embed_crops(crops), np.array(classes, "int32")
        vids = [v for v in self._scope(r.videos) if len(v["a"]["ob_emb"])]
        best0 = {v["id"]: self._obj_scores(v, Q, qcls, r.thr_low, r.class_filter) for v in vids}
        Qx, qx, n_seeds = Q, qcls, 0
        if r.expand:
            cand = [(float(b[i]), v, int(i)) for v in vids for b in [best0[v["id"]]] for i in np.flatnonzero(b >= r.expand_min)]
            cand.sort(key=lambda x: -x[0])
            seeds, scls, used = [], [], []
            for sc, v, i in cand:
                t0 = float(v["a"]["ob_t"][i])
                if any(v["id"] == u and abs(t0 - ut) < 4.0 for u, ut in used):
                    continue
                seeds.append(v["a"]["ob_emb"][i]); scls.append(int(v["a"]["ob_cls"][i])); used.append((v["id"], t0))
                if len(seeds) >= r.expand_seeds:
                    break
            if seeds:
                Qx = np.ascontiguousarray(np.vstack([Q, np.array(seeds, "float32")]))
                qx = np.concatenate([qcls, np.array(scls, "int32")])
            n_seeds = len(seeds)
        clips = []
        for v in vids:
            a = v["a"]
            b1 = self._obj_scores(v, Qx, qx, r.thr_low, r.class_filter) if r.expand else best0[v["id"]]
            ids = np.flatnonzero(b1 >= r.thr_low)
            for c in merge_hits(a["ob_t"][ids], b1[ids], v["duration"], r.gap, r.pad, r.min_hits,
                                anchor=best0[v["id"]][ids], min_anchor=r.thr_high):
                near = ids[np.abs(a["ob_t"][ids] - c["best_t"]) < 1e-3]
                boxes = []
                if len(near):
                    j = near[np.argmax(best0[v["id"]][near])]
                    boxes = [S.Box(bbox=[float(x) for x in a["ob_box"][j]], score=float(best0[v["id"]][j]))]
                clips.append(self._clip(v, c, matched_by=["object"], boxes=boxes))
        clips.sort(key=lambda c: -c.score)
        return S.ClipSearchResponse(clips=clips, info=dict(query_vectors=len(Q), expansion_seeds=n_seeds))
