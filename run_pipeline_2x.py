import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO_PATH = BASE_DIR / "clip1.mp4"

# Day-folder organization for archived clips (e.g. December / 16)
DEFAULT_CLIP_MONTH = "December"
DEFAULT_CLIP_DAY = "16"

ZONE_VEHICLE_MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "runs" / "fuelpro" / "car_zone_v1-2" / "weights" / "best.pt"
)
DOMESTIC_CARS_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "runs"
    / "fuelpro_models"
    / "domestic_cars_v1"
    / "weights"
    / "best.pt"
)
COROLLA_V1_MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "runs" / "fuelpro" / "corolla_2016_v1" / "weights" / "best.pt"
)
CAR_ONLY_MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "runs" / "fuelpro" / "car_only_v1" / "weights" / "best.pt"
)
LEGACY_MODEL_NAME_DET_PATH = (
    BASE_DIR / "runs" / "detect" / "runs" / "fuelpro" / "vehicle_det_check" / "weights" / "best.pt"
)

if DOMESTIC_CARS_MODEL_PATH.exists():
    MODEL_NAME_DET_PATH = DOMESTIC_CARS_MODEL_PATH
elif COROLLA_V1_MODEL_PATH.exists():
    MODEL_NAME_DET_PATH = COROLLA_V1_MODEL_PATH
elif CAR_ONLY_MODEL_PATH.exists():
    MODEL_NAME_DET_PATH = CAR_ONLY_MODEL_PATH
else:
    MODEL_NAME_DET_PATH = LEGACY_MODEL_NAME_DET_PATH

VEHICLE_CLS_MODEL_PATH: Path | None = None
PLATE_MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "runs" / "fuelpro" / "plate_det_check" / "weights" / "best.pt"
)

REPORTS_DIR = BASE_DIR / "reports"
FRONTEND_PUBLIC_REPORTS = BASE_DIR / "frontend" / "public" / "reports"
SAVE_ANNOTATED_VIDEO = True
SPEED_MULTIPLIER = 2.0
IMG_SIZE = 480

# Vehicle detection & model thresholds (keep model prediction intact, filter surrounding motion)
VEHICLE_CONF = 0.56
MODEL_NAME_CONF = 0.50
CLS_CONF = 0.55
IOU_THRES = 0.50

# Dwell & station qualification (require stillness beside station, ignore passing motion)
REFUEL_ZONE_MARGIN_PX = 120.0
BEHIND_STATION_TOLERANCE_PX = 10.0
PARK_DWELL_FRAMES = 5
PARK_MAX_MOVE_PX = 12.0
MIN_FRAMES_BEFORE_COUNT = 5
MIN_MODEL_VOTE_CONF = 0.50
MIN_MODEL_VOTES_TO_LOCK = 2

# Track matching, box locking & anti-double-count deduplication
SAME_SPOT_IOU_THRES = 0.35
SAME_SPOT_DIST_RATIO = 0.45
LOCKED_MATCH_DIST_RATIO = 0.65
BOX_LOCK_SMOOTH_ALPHA = 0.25
FINAL_MERGE_IOU_THRES = 0.35
FINAL_MERGE_DIST_RATIO = 0.55

# Reject small moving blobs and nested sub-boxes
MIN_VEHICLE_WIDTH_PX = 75.0
MIN_VEHICLE_HEIGHT_PX = 65.0
MIN_VEHICLE_AREA_PX = 6500.0
SUBBOX_OVERLAP_THRES = 0.55

STATIC_EXCLUSION_NORM_BOXES: list[tuple[float, float, float, float]] = [
    (0.72, 0.14, 0.85, 0.36),
]

PLATE_CHAR_CONF = 0.45
MIN_PLATE_CHARS = 4
RUN_CHAR_EVERY_N_FRAMES = 6
RUN_MODEL_EVERY_N_FRAMES = 4

EXCLUDED_LABELS = {
    "person", "people", "pedestrian", "human", "man", "men",
    "woman", "women", "child", "children", "boy", "girl",
    "attendant", "worker", "staff", "driver", "rider", "cyclist",
    "fuel_unit_zone", "fuel unit zone", "fuel_unit", "fuel unit",
    "pump", "dispenser", "nozzle", "hose", "island", "bollard",
    "bicycle", "bike", "motorcycle", "motorbike",
    "dog", "cat", "animal", "traffic light", "stop sign", "bench", "chair", "table",
}

RICKSHAW_ALIASES = {
    "rickshaw", "auto rickshaw", "auto-rickshaw", "autorickshaw",
    "three wheeler", "three-wheeler", "3-wheeler", "tuk tuk", "tuktuk", "qingqi",
}

ZONE_ALIASES = {
    "fuel_unit_zone", "fuel unit zone", "fuel_unit", "fuel unit", "pump", "dispenser", "island",
}

BLOCKED_TOKENS = {
    "person", "people", "pedestrian", "human", "man", "men",
    "woman", "women", "child", "children", "attendant", "worker",
    "driver", "rider", "pump", "dispenser", "nozzle", "hose", "zone", "island",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FuelPro AI 2x Video Pipeline")
    parser.add_argument("--video", type=str, default=str(DEFAULT_VIDEO_PATH), help="Path or stream URL of input clip")
    parser.add_argument("--month", type=str, default=DEFAULT_CLIP_MONTH, help="Archive month folder (e.g. December)")
    parser.add_argument("--day", type=str, default=DEFAULT_CLIP_DAY, help="Archive day folder (e.g. 16)")
    return parser.parse_args()


def clean_label_text(label: str) -> str:
    return " ".join(label.strip().lower().replace("_", " ").replace("-", " ").split())


def title_case_model_name(raw_label: str) -> str:
    cleaned = " ".join(raw_label.strip().replace("_", " ").replace("-", " ").split())
    return cleaned if cleaned else "Car"


def normalize_vehicle_label(label: str) -> str:
    clean = clean_label_text(label)
    if clean in RICKSHAW_ALIASES:
        return "Rickshaw"
    if clean in {"", "car", "vehicle", "0"}:
        return "Car"
    return title_case_model_name(label)


def is_zone_label(label: str, cls_id: int | None = None) -> bool:
    if cls_id == 2:
        return True
    clean = clean_label_text(label)
    return clean in {clean_label_text(item) for item in ZONE_ALIASES}


def is_allowed_vehicle_label(label: str, cls_id: int | None = None) -> bool:
    if cls_id == 1:
        return False
    clean = clean_label_text(label)
    if not clean or clean in {"1", "2"}:
        return False
    normalized_excluded = {clean_label_text(item) for item in EXCLUDED_LABELS}
    if clean in normalized_excluded:
        return False
    if set(clean.split()) & BLOCKED_TOKENS:
        return False
    return True


def box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def is_valid_vehicle_box(box: list[float], frame_w: int, frame_h: int) -> bool:
    x1, y1, x2, y2 = box
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    if w < MIN_VEHICLE_WIDTH_PX or h < MIN_VEHICLE_HEIGHT_PX:
        return False
    if box_area(box) < MIN_VEHICLE_AREA_PX:
        return False

    cx = ((x1 + x2) * 0.5) / max(1.0, float(frame_w))
    cy = ((y1 + y2) * 0.5) / max(1.0, float(frame_h))
    for nx1, ny1, nx2, ny2 in STATIC_EXCLUSION_NORM_BOXES:
        if nx1 <= cx <= nx2 and ny1 <= cy <= ny2:
            return False
    return True


def box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def box_overlap_ratio_of_smaller(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    smaller_area = max(1.0, min(box_area(a), box_area(b)))
    return inter / smaller_area


def deduplicate_nested_boxes(
    candidates: list[tuple[list[float], str, float, int]],
) -> list[tuple[list[float], str, float, int]]:
    ordered = sorted(candidates, key=lambda item: (box_area(item[0]), item[2]), reverse=True)
    kept: list[tuple[list[float], str, float, int]] = []
    for cand in ordered:
        cbox = cand[0]
        is_subbox = False
        for kbox, _, _, _ in kept:
            if box_area(kbox) > box_area(cbox) and box_overlap_ratio_of_smaller(cbox, kbox) >= SUBBOX_OVERLAP_THRES:
                is_subbox = True
                break
        if not is_subbox:
            kept.append(cand)
    return kept


def box_center_dist(a: list[float], b: list[float]) -> float:
    acx, acy = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
    bcx, bcy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
    return math.hypot(acx - bcx, acy - bcy)


def box_diag(a: list[float]) -> float:
    return max(1.0, math.hypot(max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])))


def blend_box(locked_box: list[float], new_box: list[float], alpha: float) -> list[float]:
    return [locked_box[i] * (1.0 - alpha) + new_box[i] * alpha for i in range(4)]


def get_anchor_box(cdata: dict) -> list[float] | None:
    return cdata.get("_locked_box") or cdata.get("_last_box")


def is_beside_refuel_station(car_box: list[float], zone_boxes: list[list[float]], margin: float) -> bool:
    """True when beside a refuel zone; if no zone box was detected on this frame, allow dwell check."""
    if not zone_boxes:
        return True
    car_cx = (car_box[0] + car_box[2]) * 0.5
    car_cy = (car_box[1] + car_box[3]) * 0.5

    for zbox in zone_boxes:
        zx1, zy1, zx2, zy2 = zbox
        near_x = (zx1 - margin) <= car_cx <= (zx2 + margin)
        near_y = (zy1 - margin * 0.6) <= car_cy <= (zy2 + margin)
        not_behind = car_cy >= (zy1 - BEHIND_STATION_TOLERANCE_PX)
        if near_x and near_y and not_behind:
            return True
    return False


def deduplicate_confirmed_customers(
    confirmed_ids: set[int],
    customers: dict[int, dict],
) -> list[dict]:
    ordered_cids = sorted(
        [cid for cid in confirmed_ids if cid in customers],
        key=lambda c: (1 if customers[c].get("_locked_box") else 0, customers[c].get("frames_seen", 0)),
        reverse=True,
    )
    kept_cids: list[int] = []
    for cid in ordered_cids:
        cur = customers[cid]
        cur_box = get_anchor_box(cur)
        cur_kind = cur.get("_kind", "Car")
        merged_into: int | None = None

        for kcid in kept_cids:
            kdata = customers[kcid]
            kbox = get_anchor_box(kdata)
            if kdata.get("_kind", "Car") != cur_kind or not cur_box or not kbox:
                continue
            iou = box_iou(cur_box, kbox)
            dist = box_center_dist(cur_box, kbox)
            diag = max(box_diag(cur_box), box_diag(kbox))
            if iou >= FINAL_MERGE_IOU_THRES or dist <= (FINAL_MERGE_DIST_RATIO * diag):
                merged_into = kcid
                break

        if merged_into is not None:
            parent = customers[merged_into]
            parent["frames_seen"] = max(parent.get("frames_seen", 0), cur.get("frames_seen", 0))
            parent["visits"] = parent["frames_seen"]
            parent["first_seen_sec"] = min(parent.get("first_seen_sec", 0.0), cur.get("first_seen_sec", 0.0))
            parent["last_seen_sec"] = max(parent.get("last_seen_sec", 0.0), cur.get("last_seen_sec", 0.0))
            if not parent.get("car_number") and cur.get("car_number"):
                parent["car_number"] = cur["car_number"]
                parent["plate"] = cur["plate"]
        else:
            kept_cids.append(cid)

    kept_cids.sort()
    return [
        {k: v for k, v in customers[cid].items() if not k.startswith("_")}
        for cid in kept_cids
        if is_allowed_vehicle_label(str(customers[cid].get("car_model", "")))
    ]


def resolve_weights_file(preferred: Path | None, fallback_patterns: tuple[str, ...], required: bool = False) -> Path | None:
    if preferred is not None and preferred.exists():
        return preferred
    runs_dir = BASE_DIR / "runs"
    if runs_dir.exists():
        for pattern in fallback_patterns:
            matches = sorted(runs_dir.rglob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                return matches[0]
    if required:
        raise FileNotFoundError(f"Required weights not found at {preferred}")
    return None


def detect_vehicle_model_name(
    model_det: YOLO | None,
    model_cls: YOLO | None,
    crop_bgr,
) -> tuple[str, float] | None:
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 24 or w < 24:
        return None

    pad_y = max(4, int(h * 0.08))
    pad_x = max(4, int(w * 0.08))
    padded = cv2.copyMakeBorder(crop_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    best_candidate: tuple[str, float] | None = None

    if model_det is not None:
        res = model_det.predict(source=padded, imgsz=320, conf=MODEL_NAME_CONF, verbose=False)
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            best_idx = int(res[0].boxes.conf.argmax().item())
            cls_id = int(res[0].boxes.cls[best_idx].item())
            conf_val = float(res[0].boxes.conf[best_idx].item())
            raw_name = model_det.names.get(cls_id, str(cls_id))
            if is_allowed_vehicle_label(raw_name, cls_id=cls_id):
                best_candidate = (normalize_vehicle_label(raw_name), conf_val)

    if model_cls is not None:
        cls_res = model_cls.predict(source=padded, imgsz=224, verbose=False)
        if cls_res and cls_res[0].probs is not None:
            top1_idx = int(cls_res[0].probs.top1)
            top1_conf = float(cls_res[0].probs.top1conf.item())
            raw_cls_name = model_cls.names.get(top1_idx, str(top1_idx))
            if top1_conf >= CLS_CONF and is_allowed_vehicle_label(raw_cls_name, cls_id=top1_idx):
                norm_cls = normalize_vehicle_label(raw_cls_name)
                if best_candidate is None or top1_conf > best_candidate[1]:
                    best_candidate = (norm_cls, top1_conf)

    return best_candidate


def read_plate_chars_from_crop(plate_model: YOLO, crop_bgr) -> str:
    if crop_bgr is None or crop_bgr.size == 0:
        return ""
    h, w = crop_bgr.shape[:2]
    if h < 20 or w < 35:
        return ""

    roi = crop_bgr[int(h * 0.40) :, :]
    if roi.size == 0:
        roi = crop_bgr

    char_results = plate_model.predict(
        source=roi,
        imgsz=320,
        conf=PLATE_CHAR_CONF,
        verbose=False,
    )
    if not char_results or char_results[0].boxes is None or len(char_results[0].boxes) == 0:
        return ""

    boxes = char_results[0].boxes
    items: list[tuple[float, str]] = []
    for box, cls_id in zip(boxes.xyxy.cpu().tolist(), boxes.cls.int().cpu().tolist()):
        x_center = (box[0] + box[2]) / 2.0
        label = str(plate_model.names.get(int(cls_id), "")).strip()
        if label.isalnum():
            items.append((x_center, label))

    items.sort(key=lambda pair: pair[0])
    plate_str = "".join(ch for _, ch in items)
    return plate_str if len(plate_str) >= MIN_PLATE_CHARS else ""


def format_day_int(day_num: str) -> int:
    try:
        return int(day_num.strip())
    except ValueError:
        return 1


def day_report_filename(month_name: str, day_padded: str) -> str:
    return f"report_{month_name.strip().title()}_{day_padded}.json"


def archive_clip_by_day(
    source_video: Path,
    source_clip_name: str,
    month_name: str,
    day_num: str,
    clip_stats: dict,
) -> tuple[str, dict]:
    clean_month = month_name.strip().title()
    day_int = format_day_int(day_num)
    clean_day = f"{day_int:02d}"
    day_key = f"{clean_month}/{clean_day}"
    report_name = day_report_filename(clean_month, clean_day)
    report_url = f"/reports/{report_name}"

    local_day_dir = BASE_DIR / "clips" / clean_month / clean_day
    public_day_dir = BASE_DIR / "frontend" / "public" / "clips" / clean_month / clean_day
    local_day_dir.mkdir(parents=True, exist_ok=True)
    public_day_dir.mkdir(parents=True, exist_ok=True)

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_name = f"{Path(source_clip_name).stem}_{run_stamp}{source_video.suffix}"
    shutil.copy2(source_video, local_day_dir / dest_name)
    shutil.copy2(source_video, public_day_dir / dest_name)

    web_url = f"/clips/{clean_month}/{clean_day}/{dest_name}"
    FRONTEND_PUBLIC_REPORTS.mkdir(parents=True, exist_ok=True)
    index_path = FRONTEND_PUBLIC_REPORTS / "clips_index.json"
    local_index_path = REPORTS_DIR / "clips_index.json"

    existing_clips: list[dict] = []
    if index_path.exists():
        try:
            loaded = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing_clips = loaded
            elif isinstance(loaded, dict) and isinstance(loaded.get("clips"), list):
                existing_clips = loaded["clips"]
        except json.JSONDecodeError:
            existing_clips = []

    clip_record = {
        "id": f"{clean_month}-{clean_day}-{dest_name}",
        "day_key": day_key,
        "month": clean_month,
        "day": clean_day,
        "label": f"{clean_month} {day_int}",
        "source_video": source_clip_name,
        "file_name": dest_name,
        "url": web_url,
        "report_url": report_url,
        "saved_at": datetime.now().isoformat(),
        "total_customers": clip_stats.get("total_customers", 0),
        "plates_read_count": clip_stats.get("plates_read_count", 0),
        "count_by_car_model": clip_stats.get("count_by_car_model", {}),
    }
    existing_clips.insert(0, clip_record)

    grouped_by_day: dict[str, dict] = {}
    for item in existing_clips:
        m = str(item.get("month", clean_month)).strip().title()
        d_num = format_day_int(str(item.get("day", clean_day)))
        d_padded = f"{d_num:02d}"
        k = f"{m}/{d_padded}"
        if k not in grouped_by_day:
            grouped_by_day[k] = {
                "day_key": k,
                "month": m,
                "day": d_padded,
                "label": f"{m} {d_num}",
                "report_url": f"/reports/{day_report_filename(m, d_padded)}",
                "clip_count": 0,
                "total_customers": 0,
                "plates_read_count": 0,
                "clips": [],
            }
        bucket = grouped_by_day[k]
        bucket["clip_count"] += 1
        bucket["total_customers"] += int(item.get("total_customers", 0) or 0)
        bucket["plates_read_count"] += int(item.get("plates_read_count", 0) or 0)
        bucket["clips"].append(item)

    days_list = sorted(grouped_by_day.values(), key=lambda b: (b["month"], b["day"]), reverse=True)
    index_payload = {"updated_at": datetime.now().isoformat(), "days": days_list, "clips": existing_clips}
    serialized = json.dumps(index_payload, indent=2)
    index_path.write_text(serialized, encoding="utf-8")
    local_index_path.write_text(serialized, encoding="utf-8")
    return web_url, index_payload


def draw_video_hud(frame, unique_parked_count: int, plates_read: int, model_counts: Counter, day_label: str) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (485, 132), (16, 22, 32), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (12, 12), (485, 132), (65, 85, 115), 1)

    cv2.putText(frame, f"FUELPRO 2X TELEMETRY [{day_label}]", (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (115, 215, 255), 2)
    cv2.putText(frame, f"Unique Parked Cars: {unique_parked_count}", (22, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (52, 211, 153), 2)
    cv2.putText(frame, f"Plates Read: {plates_read}", (285, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    top_models = ", ".join(f"{k}:{v}" for k, v in model_counts.most_common(3)) or "None"
    cv2.putText(frame, f"Models: {top_models[:54]}", (22, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 232, 250), 1)
    cv2.putText(frame, "Press Q to finish & archive by day", (22, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 178, 196), 1)


def main() -> None:
    args = parse_args()
    raw_source = args.video.strip()
    is_stream = raw_source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    source_arg = raw_source
    if not is_stream:
        video_path = Path(raw_source)
        if not video_path.is_absolute():
            video_path = BASE_DIR / video_path
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        source_arg = str(video_path)
        source_name = video_path.name
    else:
        source_name = "live_stream"

    clip_month = args.month.strip().title()
    day_int = format_day_int(args.day)
    clip_day = f"{day_int:02d}"
    day_label = f"{clip_month} {day_int}"

    zone_veh_weights = resolve_weights_file(
        ZONE_VEHICLE_MODEL_PATH,
        ("*car_zone*best.pt", "*vehicle_det*best.pt"),
        required=True,
    )
    model_name_weights = resolve_weights_file(
        MODEL_NAME_DET_PATH,
        ("*domestic_cars*best.pt", "*corolla_2016*best.pt", "*car_only*best.pt", "*vehicle_det*best.pt"),
        required=False,
    )
    cls_weights = resolve_weights_file(
        VEHICLE_CLS_MODEL_PATH,
        ("*cls*best.pt",),
        required=False,
    )
    plate_weights = resolve_weights_file(
        PLATE_MODEL_PATH,
        ("*plate_det*best.pt",),
        required=False,
    )

    print(f"Day archive target: {clip_month}/{clip_day} | Source: {source_name}")
    print("Zone & vehicle weights:", zone_veh_weights)
    print("Vehicle model detector weights:", model_name_weights if model_name_weights else "Disabled")
    print("Vehicle model classifier weights:", cls_weights if cls_weights else "Disabled")
    print("Plate char weights:", plate_weights if plate_weights else "Disabled")

    cap = cv2.VideoCapture(source_arg)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video/stream: {source_arg}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap.release()

    stride = max(1, int(round(SPEED_MULTIPLIER)))
    out_fps = max(1.0, fps * SPEED_MULTIPLIER)
    delay_ms = max(1, int(1000 / out_fps))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    annotated_video_path = REPORTS_DIR / "annotated_2x.mp4"
    writer = None
    if SAVE_ANNOTATED_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(annotated_video_path), fourcc, out_fps, (width, height))

    vehicle_model = YOLO(str(zone_veh_weights))
    model_name_detector = YOLO(str(model_name_weights)) if model_name_weights else None
    vehicle_classifier = YOLO(str(cls_weights)) if cls_weights else None
    plate_model = YOLO(str(plate_weights)) if plate_weights else None

    customers: dict[int, dict] = {}
    track_to_customer: dict[int, int] = {}
    model_votes: dict[int, Counter] = defaultdict(Counter)
    plate_candidates: dict[int, Counter] = defaultdict(Counter)
    counted_customer_ids: set[int] = set()
    next_customer_id = 1

    def find_matching_customer(box_xyxy: list[float], raw_track_id: int, vehicle_kind: str) -> int | None:
        if raw_track_id in track_to_customer:
            mapped_id = track_to_customer[raw_track_id]
            if mapped_id in customers and customers[mapped_id].get("_kind") == vehicle_kind:
                return mapped_id

        best_cid: int | None = None
        best_score = 0.0
        for cid, cdata in customers.items():
            if cdata.get("_kind") != vehicle_kind:
                continue
            ref_box = get_anchor_box(cdata)
            if not ref_box:
                continue
            iou = box_iou(box_xyxy, ref_box)
            dist = box_center_dist(box_xyxy, ref_box)
            diag = box_diag(ref_box)
            is_locked = bool(cdata.get("_locked_box"))
            max_dist_ratio = LOCKED_MATCH_DIST_RATIO if is_locked else SAME_SPOT_DIST_RATIO
            close_enough = dist <= (max_dist_ratio * diag)

            if iou >= SAME_SPOT_IOU_THRES or close_enough:
                score = iou + (0.6 if is_locked else 0.4) + (0.5 if close_enough else 0.0)
                if score > best_score:
                    best_score = score
                    best_cid = cid

        if best_cid is not None:
            track_to_customer[raw_track_id] = best_cid
        return best_cid

    results = vehicle_model.track(
        source=source_arg,
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=IMG_SIZE,
        conf=VEHICLE_CONF,
        iou=IOU_THRES,
        vid_stride=stride,
        verbose=False,
    )

    win_name = f"FuelPro AI - {day_label} ({source_name}) - Press Q to quit"
    processed_step = 0

    for result in results:
        processed_step += 1
        frame_bgr = result.orig_img.copy()
        fh, fw = frame_bgr.shape[:2]
        boxes = result.boxes
        now_clock = datetime.now().strftime("%I:%M %p")
        drawn_customers_this_frame: set[int] = set()

        zone_boxes: list[list[float]] = []
        raw_candidates: list[tuple[list[float], str, float, int]] = []

        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.cpu().tolist()
            cls_list = boxes.cls.int().cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            ids_list = boxes.id.int().cpu().tolist() if boxes.id is not None else list(range(1, len(xyxy_list) + 1))

            for box, cls_id, conf_val, track_id in zip(xyxy_list, cls_list, conf_list, ids_list):
                cls_int = int(cls_id)
                raw_label = vehicle_model.names.get(cls_int, str(cls_int))

                if is_zone_label(raw_label, cls_id=cls_int):
                    zone_boxes.append(box)
                    continue

                if not is_allowed_vehicle_label(raw_label, cls_id=cls_int):
                    continue

                if not is_valid_vehicle_box(box, fw, fh):
                    continue

                raw_candidates.append((box, raw_label, float(conf_val), int(track_id)))

        vehicle_candidates = deduplicate_nested_boxes(raw_candidates)

        for box, raw_label, conf_float, raw_uid in vehicle_candidates:
            clean_label = normalize_vehicle_label(raw_label)
            vehicle_kind = "Rickshaw" if clean_label == "Rickshaw" else "Car"
            sec_mark = round(processed_step / (fps / stride), 1)
            beside_station = is_beside_refuel_station(box, zone_boxes, REFUEL_ZONE_MARGIN_PX)

            cid = find_matching_customer(box, raw_uid, vehicle_kind)
            if cid is None:
                cid = next_customer_id
                next_customer_id += 1
                track_to_customer[raw_uid] = cid

            x1, y1, x2, y2 = [max(0, int(v)) for v in box]
            crop = frame_bgr[y1:y2, x1:x2]

            detected_model_conf = conf_float
            if (model_name_detector is not None or vehicle_classifier is not None) and (
                processed_step % RUN_MODEL_EVERY_N_FRAMES == 0 or cid not in model_votes
            ):
                model_guess = detect_vehicle_model_name(model_name_detector, vehicle_classifier, crop)
                if model_guess is not None:
                    m_name, m_conf = model_guess
                    detected_model_conf = max(detected_model_conf, m_conf)
                    if m_conf >= MIN_MODEL_VOTE_CONF or m_name == "Rickshaw":
                        model_votes[cid][m_name] += 1

            if not model_votes[cid]:
                model_votes[cid][vehicle_kind] += 1

            top_model, top_votes = model_votes[cid].most_common(1)[0]
            seen_frames_so_far = customers[cid]["frames_seen"] if cid in customers else 1
            best_model = (
                top_model
                if (top_votes >= MIN_MODEL_VOTES_TO_LOCK or top_model == "Rickshaw" or seen_frames_so_far >= 3)
                else vehicle_kind
            )

            if cid not in customers:
                initial_still = 1 if beside_station else 0
                is_parked_now = initial_still >= PARK_DWELL_FRAMES and MIN_FRAMES_BEFORE_COUNT <= 1
                customers[cid] = {
                    "id": cid,
                    "track_id": raw_uid,
                    "customer_name": f"Customer #{cid}",
                    "car_model": best_model,
                    "vehicle_type": best_model,
                    "car_number": "",
                    "plate": "UNREAD",
                    "pump": f"Pump 0{((cid - 1) % 4) + 1}",
                    "fuel_est": "—",
                    "confidence": f"{round(detected_model_conf * 100, 1)}%",
                    "model_confidence_max": round(detected_model_conf, 3),
                    "frames_seen": 1,
                    "first_seen_sec": sec_mark,
                    "last_seen_sec": sec_mark,
                    "time": now_clock,
                    "last_seen": now_clock,
                    "visits": 1,
                    "total_litres": "—",
                    "status": "Tracking",
                    "_kind": vehicle_kind,
                    "_last_box": box,
                    "_locked_box": list(box) if is_parked_now else None,
                    "_still_frames": initial_still,
                    "_parked_beside_station": is_parked_now,
                }
            else:
                entry = customers[cid]
                prev_box = get_anchor_box(entry)
                moved_px = box_center_dist(box, prev_box) if prev_box else 999.0

                if beside_station and moved_px <= PARK_MAX_MOVE_PX:
                    entry["_still_frames"] += 1
                else:
                    entry["_still_frames"] = 0

                if (
                    entry["_still_frames"] >= PARK_DWELL_FRAMES
                    and (entry["frames_seen"] + 1) >= MIN_FRAMES_BEFORE_COUNT
                ):
                    entry["_parked_beside_station"] = True
                    if entry.get("_locked_box") is None:
                        entry["_locked_box"] = list(box)
                    elif moved_px <= (PARK_MAX_MOVE_PX * 1.5):
                        entry["_locked_box"] = blend_box(entry["_locked_box"], box, BOX_LOCK_SMOOTH_ALPHA)

                entry["frames_seen"] += 1
                entry["visits"] = entry["frames_seen"]
                entry["last_seen_sec"] = sec_mark
                entry["last_seen"] = now_clock
                entry["car_model"] = best_model
                entry["vehicle_type"] = best_model
                entry["_last_box"] = box
                if detected_model_conf > entry["model_confidence_max"]:
                    entry["model_confidence_max"] = round(detected_model_conf, 3)
                    entry["confidence"] = f"{round(detected_model_conf * 100, 1)}%"

            entry = customers[cid]
            qualifies_to_count = (
                cid in counted_customer_ids
                or (
                    bool(entry.get("_parked_beside_station"))
                    and is_allowed_vehicle_label(str(entry.get("car_model", "")))
                )
            )

            if qualifies_to_count:
                counted_customer_ids.add(cid)
                entry["_parked_beside_station"] = True
                if entry.get("_locked_box") is None:
                    entry["_locked_box"] = list(box)
                entry["status"] = "Plate Read" if entry["car_number"] else "Counted"
            else:
                entry["status"] = "Tracking"

            if plate_model is not None and (processed_step % RUN_CHAR_EVERY_N_FRAMES == 0):
                plate_text = read_plate_chars_from_crop(plate_model, crop)
                if len(plate_text) >= MIN_PLATE_CHARS:
                    plate_candidates[cid][plate_text] += 1
                    best_plate, _ = plate_candidates[cid].most_common(1)[0]
                    entry["car_number"] = best_plate
                    entry["plate"] = best_plate
                    if qualifies_to_count:
                        entry["status"] = "Plate Read"

            if cid not in drawn_customers_this_frame:
                drawn_customers_this_frame.add(cid)
                display_box = entry.get("_locked_box") if qualifies_to_count and entry.get("_locked_box") else box
                dx1, dy1, dx2, dy2 = [int(v) for v in display_box]
                plate_disp = entry["car_number"] or "Unread"
                state_tag = "LOCKED & COUNTED" if qualifies_to_count else f"DWELL {entry['_still_frames']}/{PARK_DWELL_FRAMES}"
                tag = f"Cust#{cid} | {entry['car_model']} | {state_tag} | {plate_disp}"
                box_color = (52, 211, 153) if qualifies_to_count else (115, 215, 255)
                cv2.rectangle(frame_bgr, (dx1, dy1), (dx2, dy2), box_color, 2)
                text_y = max(22, dy1 - 8)
                cv2.putText(frame_bgr, tag, (dx1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 4)
                cv2.putText(frame_bgr, tag, (dx1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2)

        confirmed_rows = deduplicate_confirmed_customers(counted_customer_ids, customers)
        unique_parked_count = len(confirmed_rows)
        plates_read = sum(1 for r in confirmed_rows if r["car_number"])
        model_counts = Counter(r["car_model"] for r in confirmed_rows)

        draw_video_hud(frame_bgr, unique_parked_count, plates_read, model_counts, day_label)

        if writer is not None:
            out_frame = (
                frame_bgr
                if (frame_bgr.shape[1], frame_bgr.shape[0]) == (width, height)
                else cv2.resize(frame_bgr, (width, height))
            )
            writer.write(out_frame)

        cv2.imshow(win_name, frame_bgr)
        if (cv2.waitKey(delay_ms) & 0xFF) == ord("q"):
            break

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    rows = deduplicate_confirmed_customers(counted_customer_ids, customers)
    total_customers = len(rows)
    plates_read = sum(1 for r in rows if r["car_number"])
    plates_unread = total_customers - plates_read
    model_counts = Counter(r["car_model"] for r in rows)

    clip_stats = {
        "total_customers": total_customers,
        "plates_read_count": plates_read,
        "count_by_car_model": dict(model_counts),
    }

    archived_clip_url = "/reports/annotated_2x.mp4"
    clips_index_data: dict = {"days": [], "clips": []}
    if annotated_video_path.exists():
        archived_clip_url, clips_index_data = archive_clip_by_day(
            source_video=annotated_video_path,
            source_clip_name=source_name,
            month_name=clip_month,
            day_num=clip_day,
            clip_stats=clip_stats,
        )

    csv_path = REPORTS_DIR / "vehicle_visits.csv"
    json_path = REPORTS_DIR / "dashboard_summary.json"
    day_report_name = day_report_filename(clip_month, clip_day)
    local_day_report = REPORTS_DIR / day_report_name
    public_day_report = FRONTEND_PUBLIC_REPORTS / day_report_name
    stamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    history_json_path = REPORTS_DIR / f"dashboard_summary_{stamp_str}.json"

    headers = [
        "id",
        "track_id",
        "customer_name",
        "car_model",
        "vehicle_type",
        "car_number",
        "plate",
        "pump",
        "fuel_est",
        "confidence",
        "model_confidence_max",
        "frames_seen",
        "first_seen_sec",
        "last_seen_sec",
        "time",
        "last_seen",
        "visits",
        "total_litres",
        "status",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=headers)
        writer_csv.writeheader()
        for r in rows:
            writer_csv.writerow({h: r.get(h, "") for h in headers})

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "day_key": f"{clip_month}/{clip_day}",
        "day_label": day_label,
        "report_url": f"/reports/{day_report_name}",
        "video_source": source_name,
        "archived_video_url": archived_clip_url,
        "model_weights_used": {
            "zone_vehicle": str(zone_veh_weights),
            "vehicle_model": str(model_name_weights) if model_name_weights else None,
            "vehicle_classifier": str(cls_weights) if cls_weights else None,
            "plate": str(plate_weights) if plate_weights else None,
        },
        "total_customers": total_customers,
        "vehicles_detected": total_customers,
        "plates_read_count": plates_read,
        "plates_unread_count": plates_unread,
        "count_by_car_model": dict(model_counts),
        "days": clips_index_data.get("days", []),
        "clips": clips_index_data.get("clips", []),
        "vehicles": rows,
        "detections": rows,
    }

    serialized_summary = json.dumps(summary_payload, indent=2)
    json_path.write_text(serialized_summary, encoding="utf-8")
    history_json_path.write_text(serialized_summary, encoding="utf-8")
    local_day_report.write_text(serialized_summary, encoding="utf-8")
    FRONTEND_PUBLIC_REPORTS.mkdir(parents=True, exist_ok=True)
    public_day_report.write_text(serialized_summary, encoding="utf-8")

    print(
        f"Done ({day_label}). Unique parked customers: {total_customers} | "
        f"Plates read: {plates_read} | Models: {dict(model_counts)}"
    )
    print(f"Saved day report: {public_day_report}")


if __name__ == "__main__":
    main()
