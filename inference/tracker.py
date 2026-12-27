from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Tuple


@dataclass
class TrackedObject:
    track_id: int
    tracking_code: str
    vehicle_type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    first_seen: datetime
    last_seen: datetime
    frames_seen: int = 1
    plate_number: str = "PENDING"
    plate_confidence: float = 0.0
    make: str = "Unknown"
    model: str = "Unknown"
    color: str = "Unknown"
    history_centers: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def dwell_seconds(self) -> float:
        return max(0.0, (self.last_seen - self.first_seen).total_seconds())


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


class ByteTrackManager:
    def __init__(self, iou_threshold: float = 0.30, max_missing_frames: int = 20):
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames
        self._next_id = 1
        self._tracks: Dict[int, TrackedObject] = {}
        self._missing: Dict[int, int] = {}

    def update(self, detections: List[Dict], timestamp: datetime) -> List[TrackedObject]:
        matched_track_ids = set()
        active_results: List[TrackedObject] = []

        for det in detections:
            bbox = tuple(int(v) for v in det["bbox"])
            best_tid = None
            best_score = self.iou_threshold

            for tid, trk in self._tracks.items():
                if tid in matched_track_ids:
                    continue
                score = _iou(bbox, trk.bbox)
                if score >= best_score:
                    best_score = score
                    best_tid = tid

            cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
            if best_tid is not None:
                trk = self._tracks[best_tid]
                trk.bbox = bbox
                trk.confidence = max(trk.confidence, float(det["confidence"]))
                trk.vehicle_type = det.get("vehicle_type", trk.vehicle_type)
                trk.last_seen = timestamp
                trk.frames_seen += 1
                trk.history_centers.append((cx, cy))
                self._missing[best_tid] = 0
                matched_track_ids.add(best_tid)
                active_results.append(trk)
            else:
                tid = self._next_id
                self._next_id += 1
                trk = TrackedObject(
                    track_id=tid,
                    tracking_code=f"{tid:03d}",
                    vehicle_type=det.get("vehicle_type", "car"),
                    bbox=bbox,
                    confidence=float(det["confidence"]),
                    first_seen=timestamp,
                    last_seen=timestamp,
                    frames_seen=1,
                    history_centers=[(cx, cy)],
                )
                self._tracks[tid] = trk
                self._missing[tid] = 0
                matched_track_ids.add(tid)
                active_results.append(trk)

        for tid in list(self._tracks.keys()):
            if tid not in matched_track_ids:
                self._missing[tid] = self._missing.get(tid, 0) + 1
                if self._missing[tid] > self.max_missing_frames:
                    del self._tracks[tid]
                    self._missing.pop(tid, None)

        return active_results
