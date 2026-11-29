"""The API contract. Both the real engine and dummy.py return these shapes."""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel

PHOTO_FLAGS = ["blurry", "overexposed", "underexposed", "low_contrast", "low_res",
               "closed_eyes", "open_mouth", "not_facing"]
VIDEO_FLAGS = ["blurry", "shaky", "overexposed", "underexposed", "mostly_unusable", "too_short"]
PHOTO_SORTS = ["score", "blur", "brightness", "darkest", "closed_eyes", "open_mouth", "not_facing"]
VIDEO_SORTS = ["score", "duration", "shaky", "blur", "brightness", "darkest"]
FACE_ANGLES = ["frontal", "side", "up_down", "no_face"]
CAM_ANGLES = ["eye_level", "low_angle", "high_angle", "top_down"]
SHOT_SIZES = ["close_up", "medium", "wide"]


# ---------------------------------------------------------------- library
class SkippedFile(BaseModel):
    path: str
    reason: str


class OpenResult(BaseModel):
    folder: str
    photos: int
    videos: int
    skipped: list[SkippedFile] = []


class Summary(BaseModel):
    folder: Optional[str] = None
    photos: int = 0
    videos: int = 0
    analyzed_photos: int = 0
    analyzed_videos: int = 0
    photo_flags: dict[str, int] = {}
    video_flags: dict[str, int] = {}
    photo_dup_groups: int = 0
    video_dup_groups: int = 0
    backend: str = ""


# ---------------------------------------------------------------- photos
class PhotoFilter(BaseModel):
    has: list[str] = []
    lacks: list[str] = []
    people_min: Optional[int] = None
    people_max: Optional[int] = None
    face_angle: Optional[str] = None
    cam_angle: Optional[str] = None
    shot_size: Optional[str] = None
    obj: Optional[str] = None                 # YOLO class name, e.g. "dog"
    min_score: Optional[float] = None
    brightness_min: Optional[float] = None    # mean gray level 0-255 ("exposure / opacity")
    brightness_max: Optional[float] = None
    dedupe_best: bool = False
    sort_by: str = "score"
    limit: Optional[int] = None


class PhotoItem(BaseModel):
    key: str
    name: str
    path: str
    w: int = 0
    h: int = 0
    score: float
    flags: list[str] = []
    people: int = 0
    face_angle: str = "no_face"
    cam_angle: str = ""
    shot_size: str = ""
    sharp: float = 0.0
    mean: float = 0.0
    dup_group: Optional[int] = None
    dup_best: bool = True
    sim: Optional[float] = None               # set on search results (raw similarity)
    match: Optional[float] = None             # 0..1 match confidence on search results
    recommended: bool = False
    reason: str = ""
    q_sharp: float = 0.0                      # 0..1 quality bars for the review panel
    q_exposure: float = 0.0
    q_eyes: float = 1.0


class PhotoDetail(PhotoItem):
    objects: dict[str, int] = {}
    n_faces: int = 0
    min_ear: float = 0.0
    max_mar: float = 0.0
    max_yaw: float = 0.0
    group: list[PhotoItem] = []               # other members of the duplicate group


class PhotoListResponse(BaseModel):
    total: int
    items: list[PhotoItem]


class TextSearchReq(BaseModel):
    query: str
    top_k: int = 30
    filter: Optional[PhotoFilter] = None


class RefSearchReq(BaseModel):
    ref_path: str                             # reference photo on this machine
    top_k: int = 30
    thr: Optional[float] = None               # person / smile: ArcFace cosine threshold
    mirror: bool = True                       # pose: also match left/right flipped
    max_yaw: float = 40.0                     # smile
    object_index: int = 0                     # object: which detected object in the ref photo
    crop_box: Optional[list[int]] = None      # object: x1,y1,x2,y2 on the original ref photo
    filter: Optional[PhotoFilter] = None


# ---------------------------------------------------------------- videos
class VideoFilter(BaseModel):
    has: list[str] = []
    lacks: list[str] = []
    min_score: Optional[float] = None
    min_duration: Optional[float] = None
    dedupe_best: bool = False
    sort_by: str = "score"
    limit: Optional[int] = None


class Segment(BaseModel):
    start: float
    end: float


class VideoItem(BaseModel):
    id: str
    name: str
    path: str
    duration: float
    fps: float = 0.0
    w: int = 0
    h: int = 0
    score: float
    flags: list[str] = []
    stability: float = 1.0                    # 0..1, 1 = steady
    sharp: float = 0.0
    mean: float = 0.0
    unusable_fraction: float = 0.0
    n_people_max: int = 0
    dup_group: Optional[int] = None
    dup_best: bool = True
    segments: list[Segment] = []              # usable segments (sharp, steady, exposed)
    recommended: bool = False
    reason: str = ""
    q_sharp: float = 0.0
    q_exposure: float = 0.0


class Span(BaseModel):
    start: float
    end: float
    state: Literal["usable", "shaky", "blurred"]


class VideoDetail(VideoItem):
    spans: list[Span] = []                    # contiguous, covers the whole clip
    timeline: dict[str, list[float]] = {}     # t, sharp, mean, motion, usable(0/1)
    similar: list[VideoItem] = []


class VideoListResponse(BaseModel):
    total: int
    items: list[VideoItem]


class Box(BaseModel):
    bbox: list[float]                         # normalised x1,y1,x2,y2
    score: float = 0.0
    match: bool = True


class Clip(BaseModel):
    video_id: str
    video: str
    start: float
    end: float
    peak_t: float
    score: float
    tier: Optional[Literal["strong", "weak"]] = None
    hits: int = 1
    matched_by: list[str] = []
    boxes: list[Box] = []


class ClipSearchResponse(BaseModel):
    clips: list[Clip]
    info: dict = {}


class VideoScope(BaseModel):
    videos: Optional[list[str]] = None        # video ids; None = all


class MomentReq(VideoScope):
    query: str
    prompts: Optional[list[str]] = None
    floor: float = 0.04
    strong: float = 0.10
    k_std: float = 0.3
    merge_gap: float = 2.5
    pad_sec: float = 1.0
    extend_ratio: float = 0.5
    min_hits: int = 1
    crop_weight: float = 1.0
    require_person_for_person_query: bool = True
    exclusive: bool = False
    exclusive_ratio: float = 0.4


class PersonVideoReq(VideoScope):
    photos: list[str]                         # reference photo paths (same person)
    thr_low: float = 0.32
    thr_high: float = 0.50
    expand: bool = True
    expand_seeds: int = 8
    expand_min: float = 0.55
    gap: float = 3.0
    pad: float = 1.5
    min_hits: int = 1


class TogetherReq(VideoScope):
    photos: list[str]                         # one group photo, or one photo per person
    thr_low: float = 0.32
    thr_high: float = 0.50
    window: float = 1.5
    gap: float = 3.0
    pad: float = 1.5
    min_hits: int = 1
    min_people: Optional[int] = None


class ObjectVideoReq(VideoScope):
    photos: list[str]
    object_index: int = 0
    crop_box: Optional[list[int]] = None
    thr_low: float = 0.45
    thr_high: float = 0.60
    class_filter: bool = True
    expand: bool = True
    expand_seeds: int = 8
    expand_min: float = 0.70
    gap: float = 3.0
    pad: float = 1.5
    min_hits: int = 1


class QueryObject(BaseModel):
    index: int
    name: str
    bbox: list[int]


# ---------------------------------------------------------------- export / jobs / settings
class ClipRef(BaseModel):
    video_id: str
    start: float
    end: float
    label: Optional[str] = None


class ExportReq(BaseModel):
    out_dir: str
    photos: list[str] = []                    # photo keys
    clips: list[ClipRef] = []                 # cut with ffmpeg
    videos: list[str] = []                    # whole videos (copied)
    subfolder: Optional[str] = None
    reencode: bool = True                     # False = fast stream copy (cuts snap to keyframes)
    write_manifest: bool = True


class ExportResult(BaseModel):
    out_dir: str
    photos: int = 0
    clips: int = 0
    videos: int = 0
    failed: list[str] = []
    manifest: Optional[str] = None


class Job(BaseModel):
    id: str
    kind: str
    state: Literal["running", "done", "error", "cancelled"] = "running"
    done: int = 0
    total: int = 0
    message: str = ""
    result: Optional[dict] = None
    error: Optional[str] = None


class SettingsPayload(BaseModel):
    th: dict = {}
    index: dict = {}


# ---------------------------------------------------------------- review (browser UI)
class Tile(BaseModel):
    id: str
    kind: Literal["photo", "video"]
    name: str
    score: float
    status: Literal["keep", "reject"]         # explicit decision, else auto (recommended -> keep)
    decided: bool = False
    recommended: bool = False
    reason: str = ""
    label: str = ""
    tone: Literal["good", "warn", "bad", "info"] = "info"
    badge: str = ""                           # score (photos) or duration (videos)
    flags: list[str] = []
    people: int = 0
    dup_group: Optional[int] = None
    duration: float = 0.0
    match: Optional[float] = None
    q_sharp: float = 0.0
    q_exposure: float = 0.0
    q_eyes: float = 1.0
    stability: float = 1.0
    face_angle: str = ""
    cam_angle: str = ""
    w: int = 0
    h: int = 0


class TileList(BaseModel):
    total: int
    items: list[Tile]


class ReviewFilters(BaseModel):
    view: str = "all"                         # all | recommended | rejected | duplicates | videos
    hide_blurry: bool = False
    hide_closed_eyes: bool = False
    hide_exposure: bool = False
    people: str = "any"                       # any | 0 | 1 | 2 | 3-5 | 6+
    exposure: str = "any"                     # any | under | normal | over
    angle: str = "any"                        # any | frontal | side | up_down | low_angle | high_angle | top_down | hazy
    sort: str = "name"                        # name | score | score_asc


class ReviewSearchReq(ReviewFilters):
    text: Optional[str] = None
    ref_path: Optional[str] = None
    top_k: int = 80


class MomentOut(BaseModel):
    video_id: str
    video: str
    start: float
    end: float
    peak_t: float
    score: float
    tier: Optional[str] = None


class ReviewSearchResp(BaseModel):
    items: list[Tile]
    moments: list[MomentOut] = []
    info: dict = {}


class ReviewCounts(BaseModel):
    analyzed: bool = False
    all: int = 0
    recommended: int = 0
    rejected: int = 0
    duplicates: int = 0
    videos: int = 0
    keep_photos: int = 0
    keep_videos: int = 0
    keep_clips: int = 0
    keep_total: int = 0


class DecideReq(BaseModel):
    ids: list[str]
    state: Literal["keep", "reject", "auto"]


class ClipDecision(BaseModel):
    action: Literal["add", "remove"]
    clip: ClipRef


class ExportKept(BaseModel):
    out_dir: str
    subfolder: Optional[str] = None
    reencode: bool = True
