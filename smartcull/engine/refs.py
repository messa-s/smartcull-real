"""Reference-photo helpers shared by photo and video search (face / object queries)."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps

from .media import load_rgb, pil_to_bgr, resize_w
from .models import Models, Obj


def ref_faces(path: str, M: Models, min_px: int, mirror: bool = True) -> list:
    """Largest face of the reference photo (+ its mirror image: more robust, nearly free)."""
    img, _, _ = load_rgb(path, 1600)
    bgr = pil_to_bgr(img)
    out = []
    for variant in ([bgr, cv2.flip(bgr, 1)] if mirror else [bgr]):
        fs = [f for f in M.faces(variant) if f.det >= 0.5 and min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) >= min_px]
        if fs:
            out.append(max(fs, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
    if not out:
        raise ValueError(f"No usable face in reference photo: {path}")
    return out


def ref_people(path: str, M: Models, min_px: int) -> list[dict]:
    """Every usable face in the photo counts as one person (largest first)."""
    img, _, _ = load_rgb(path, 1600)
    bgr = pil_to_bgr(img)
    fs = sorted([f for f in M.faces(bgr) if f.det >= 0.5 and min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) >= min_px],
                key=lambda f: -(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return [dict(emb=f.emb) for f in fs]


def ref_objects(path: str, M: Models, crop_box=None) -> tuple[np.ndarray, list[Obj]]:
    """Non-person objects YOLO finds in the reference photo, largest first.
    crop_box = (x1,y1,x2,y2) pixels of the ORIGINAL photo to point at the object yourself."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    bgr = pil_to_bgr(img)
    if crop_box:
        x1, y1, x2, y2 = crop_box
        bgr = bgr[max(0, y1):y2, max(0, x1):x2]
    bgr = resize_w(bgr, 1280)
    objs = [o for o in M.objects(bgr, 0.25) if o.name != "person"]
    objs.sort(key=lambda o: -(o.bbox[2] - o.bbox[0]) * (o.bbox[3] - o.bbox[1]))
    return bgr, objs


def ref_crop(path: str, M: Models, index: int = 0, crop_box=None) -> tuple[np.ndarray, str | None]:
    bgr, objs = ref_objects(path, M, crop_box)
    if not objs:
        return bgr, None                       # whole photo, class filter off
    o = objs[index] if index < len(objs) else objs[0]
    x1, y1, x2, y2 = o.bbox
    return bgr[max(0, y1):y2, max(0, x1):x2], o.name
