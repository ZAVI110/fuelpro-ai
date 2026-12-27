from typing import List, Tuple
import cv2
import numpy as np
from inference.tracker import TrackedObject

CATEGORY_COLORS = {
    "car": (245, 158, 11),
    "motorcycle": (16, 185, 129),
    "bus": (168, 85, 247),
    "truck": (249, 115, 22),
    "van": (59, 130, 246),
}


def draw_vehicle_annotations(
    frame: np.ndarray,
    tracks: List[TrackedObject],
    plate_boxes: List[Tuple[int, int, int, int, str, float]] | None = None,
) -> np.ndarray:
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    for trk in tracks:
        x1, y1, x2, y2 = trk.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = CATEGORY_COLORS.get(trk.vehicle_type.lower(), (59, 130, 246))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        if len(trk.history_centers) > 1:
            pts = np.array(trk.history_centers[-15:], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2)

        lines = [
            f"{trk.vehicle_type.upper()} | ID: {trk.tracking_code} | Conf: {int(round(trk.confidence * 100))}%",
            f"PLATE: {trk.plate_number}",
            f"MAKE: {trk.make.upper()}",
            f"MODEL: {trk.model.upper()}",
            f"COLOR: {trk.color.upper()}",
        ]
        line_h = 18
        box_h = line_h * len(lines) + 8
        box_w = max(210, max(len(line) for line in lines) * 8 + 14)
        top_y = max(4, y1 - box_h - 4)

        cv2.rectangle(annotated, (x1, top_y), (min(w - 4, x1 + box_w), min(h - 4, top_y + box_h)), (15, 23, 42), -1)
        cv2.rectangle(annotated, (x1, top_y), (min(w - 4, x1 + box_w), min(h - 4, top_y + box_h)), color, 1)

        for idx, text in enumerate(lines):
            ty = top_y + 15 + idx * line_h
            cv2.putText(annotated, text, (x1 + 6, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    if plate_boxes:
        for px1, py1, px2, py2, p_text, p_conf in plate_boxes:
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (34, 197, 94), 2)
            label = f"PK PLATE: {p_text} ({int(round(p_conf * 100))}%)"
            cv2.putText(annotated, label, (px1, max(16, py1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (34, 197, 94), 2, cv2.LINE_AA)

    return annotated
