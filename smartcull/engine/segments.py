"""Pure-numpy clip building: per-timestamp scores -> clips. Ported from the Colab notebooks."""
from __future__ import annotations

import numpy as np


def person_boxes(crops, ratio):
    """All people at one timestamp. A person 'matches' if score >= ratio * best person's score."""
    if not crops:
        return []
    best = max(s for s, _ in crops)
    return [{"bbox": b, "score": round(float(s), 4), "match": bool(s >= ratio * best)} for s, b in crops]


def build_segments(entries, floor=0.04, k_std=0.3, merge_gap=2.5, pad_sec=1.0, extend_ratio=0.5,
                   require_person=False, exclusive=False, exclusive_ratio=0.4, min_hits=1):
    """One video's per-timestamp scores -> clips (text moment retrieval).
    1. seeds = timestamps >= max(floor, mean + k_std*std)   2. seeds within merge_gap form one clip
    3. clips grow while neighbours stay >= max(floor, extend_ratio*peak)   4. pad, merge overlaps.
    exclusive: timestamps where a NON-matching person is visible are never merged over or padded into."""
    entries = sorted(entries, key=lambda e: e["timestamp"])
    n = len(entries)
    if n == 0:
        return []
    ts = np.array([e["timestamp"] for e in entries], dtype=np.float64)
    sc = np.array([e["score"] for e in entries], dtype=np.float64)
    ok = np.ones(n, dtype=bool)
    blocked = np.zeros(n, dtype=bool)
    if require_person:
        ok &= np.array([e["has_person"] for e in entries], dtype=bool)
    if exclusive:
        all_match = np.array([bool(e["crops"]) and all(b["match"] for b in person_boxes(e["crops"], exclusive_ratio))
                              for e in entries], dtype=bool)
        blocked = np.array([bool(e["crops"]) for e in entries], dtype=bool) & ~all_match
        ok &= all_match
    dt = float(np.median(np.diff(ts))) if n > 1 else 0.5

    thr = max(floor, float(sc.mean() + k_std * sc.std()))
    seeds = np.flatnonzero((sc >= thr) & ok)
    if seeds.size == 0:
        return []
    clusters, cur = [], [int(seeds[0])]
    for i in seeds[1:]:
        i = int(i)
        if ts[i] - ts[cur[-1]] <= merge_gap and not blocked[cur[-1] + 1:i].any():
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)

    segs = []
    for members in clusters:
        if len(members) < min_hits:
            continue
        peak = max(members, key=lambda i: sc[i])
        lo, hi = members[0], members[-1]
        if extend_ratio > 0:
            low_thr = max(floor, extend_ratio * sc[peak])
            while lo > 0 and ok[lo - 1] and sc[lo - 1] >= low_thr and ts[lo] - ts[lo - 1] <= merge_gap:
                lo -= 1
            while hi < n - 1 and ok[hi + 1] and sc[hi + 1] >= low_thr and ts[hi + 1] - ts[hi] <= merge_gap:
                hi += 1
        start, end = float(ts[lo]) - pad_sec, float(ts[hi]) + pad_sec
        before, after = np.flatnonzero(blocked[:lo]), np.flatnonzero(blocked[hi + 1:])
        if before.size:
            start = max(start, float(ts[before[-1]]) + dt / 2)
        if after.size:
            end = min(end, float(ts[hi + 1 + after[0]]) - dt / 2)
        boxes = person_boxes(entries[peak]["crops"], exclusive_ratio)
        segs.append({"start": max(0.0, round(start, 2)), "end": round(end, 2),
                     "peak_timestamp": round(float(ts[peak]), 2), "peak_score": round(float(sc[peak]), 4),
                     "matched_by": sorted({entries[i]["source"] for i in range(lo, hi + 1) if ok[i]}),
                     "n_hits": len(members), "n_people": len(boxes), "boxes": boxes})
    if not segs:
        return []
    segs.sort(key=lambda s: s["start"])
    merged = [segs[0]]
    for s in segs[1:]:
        m = merged[-1]
        if s["start"] <= m["end"]:
            m["end"] = max(m["end"], s["end"])
            if s["peak_score"] > m["peak_score"]:
                for k in ("peak_timestamp", "peak_score", "n_people", "boxes"):
                    m[k] = s[k]
            m["matched_by"] = sorted(set(m["matched_by"]) | set(s["matched_by"]))
            m["n_hits"] += s["n_hits"]
        else:
            merged.append(s)
    return merged


def merge_hits(times, scores, duration, gap, pad, min_hits, anchor=None, min_anchor=0.0):
    """Group hit times into clips (face / object search). Kept only if strongest `anchor` >= min_anchor."""
    if len(times) == 0:
        return []
    order = np.argsort(times)
    times, scores = times[order], scores[order]
    anchor = scores if anchor is None else anchor[order]
    clips, start = [], 0
    for i in range(1, len(times) + 1):
        if i == len(times) or times[i] - times[i - 1] > gap:
            ts, aa = times[start:i], anchor[start:i]
            start = i
            if len(ts) < min_hits or aa.max() < min_anchor:
                continue
            clips.append(dict(start=float(max(0, ts[0] - pad)), end=float(min(duration, ts[-1] + pad)),
                              score=float(aa.max()), best_t=float(ts[int(np.argmax(aa))]), hits=int(len(ts))))
    return clips
