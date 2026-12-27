from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from backend.app.core.config import settings
from backend.app.core.plate_validator import validate_pakistan_plate
from inference.annotator import draw_vehicle_annotations
from inference.tracker import ByteTrackManager

VEHICLE_CLASS_MAP = {
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "van": "van",
}


class FuelProVisionPipeline:
    def __init__(
        self,
        vehicle_weights: Optional[str] = None,
        plate_weights: Optional[str] = None,
        confidence_threshold: float = 0.50,
        enable_vehicle_det: bool = True,
        enable_plate_det: bool = True,
        enable_ocr: bool = True,
        enable_attributes: bool = False,
        enable_tracking: bool = True,
    ):
        self.confidence_threshold = confidence_threshold
        self.enable_vehicle_det = enable_vehicle_det
        self.enable_plate_det = enable_plate_det
        self.enable_ocr = enable_ocr
        self.enable_attributes = enable_attributes
        self.enable_tracking = enable_tracking
        self.tracker = ByteTrackManager()

        self.vehicle_model = None
        self.plate_model = None
        self.ocr_engine = None
        self._load_models(
            vehicle_weights or settings.default_vehicle_model,
            plate_weights or settings.default_plate_model,
        )

    def _load_models(self, vehicle_weights: str, plate_weights: str):
        try:
            from ultralytics import YOLO
            self.vehicle_model = YOLO(vehicle_weights)
        except Exception:
            self.vehicle_model = None

        if plate_weights and Path(plate_weights).exists():
            try:
                from ultralytics import YOLO
                self.plate_model = YOLO(plate_weights)
            except Exception:
                self.plate_model = None

        if self.enable_ocr:
            try:
                from paddleocr import PaddleOCR
                self.ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            except Exception:
                self.ocr_engine = None

    def _detect_vehicles(self, frame: np.ndarray) -> List[Dict]:
        if not self.enable_vehicle_det or self.vehicle_model is None:
            return []
        results = self.vehicle_model.predict(frame, conf=self.confidence_threshold, verbose=False)
        detections: List[Dict] = []
        for res in results:
            names = res.names or {}
            for box in res.boxes:
                conf = float(box.conf[0].item())
                if conf < self.confidence_threshold:
                    continue
                cls_id = int(box.cls[0].item())
                raw_name = str(names.get(cls_id, "car")).lower()
                if raw_name in VEHICLE_CLASS_MAP or raw_name in {"car", "motorcycle", "bus", "truck"}:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    detections.append({
                        "bbox": (x1, y1, x2, y2),
                        "vehicle_type": VEHICLE_CLASS_MAP.get(raw_name, raw_name),
                        "confidence": conf,
                    })
        return detections

    def _preprocess_plate_crop(self, crop: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        resized = cv2.resize(enhanced, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    def _run_ocr_on_crop(self, crop: np.ndarray) -> Tuple[str, float]:
        if crop.size == 0 or self.ocr_engine is None:
            return "UNREADABLE", 0.0
        proc = self._preprocess_plate_crop(crop)
        try:
            ocr_out = self.ocr_engine.ocr(proc, cls=True)
            tokens, scores = [], []
            for block in ocr_out or []:
                for line in block or []:
                    txt = line[1][0]
                    sc = float(line[1][1])
                    if txt:
                        tokens.append(txt)
                        scores.append(sc)
            if not tokens:
                return "UNREADABLE", 0.0
            return " ".join(tokens), sum(scores) / len(scores)
        except Exception:
            return "UNREADABLE", 0.0

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int = 0,
        timestamp_sec: float = 0.0,
        crop_output_dir: Optional[Path] = None,
    ) -> Tuple[np.ndarray, List[Dict]]:
        now = datetime.utcnow()
        raw_dets = self._detect_vehicles(frame)
        tracks = self.tracker.update(raw_dets, now) if self.enable_tracking else []
        plate_overlays: List[Tuple[int, int, int, int, str, float]] = []
        events: List[Dict] = []

        for trk in tracks:
            vx1, vy1, vx2, vy2 = trk.bbox
            veh_crop = frame[max(0, vy1):max(1, vy2), max(0, vx1):max(1, vx2)]
            plate_text = trk.plate_number
            plate_conf = trk.plate_confidence
            crop_saved_path: Optional[str] = None

            if self.enable_plate_det and self.plate_model is not None and veh_crop.size > 0:
                p_results = self.plate_model.predict(veh_crop, conf=max(0.25, self.confidence_threshold * 0.8), verbose=False)
                for pres in p_results:
                    for pbox in pres.boxes:
                        px1, py1, px2, py2 = [int(v) for v in pbox.xyxy[0].tolist()]
                        plate_crop = veh_crop[max(0, py1):max(1, py2), max(0, px1):max(1, px2)]
                        if self.enable_ocr and plate_crop.size > 0:
                            raw_txt, ocr_sc = self._run_ocr_on_crop(plate_crop)
                            if raw_txt != "UNREADABLE" and ocr_sc >= plate_conf:
                                info = validate_pakistan_plate(raw_txt)
                                plate_text = str(info["normalized_plate"])
                                plate_conf = round(ocr_sc, 3)
                                trk.plate_number = plate_text
                                trk.plate_confidence = plate_conf
                        plate_overlays.append((vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2, plate_text, plate_conf))
                        if crop_output_dir and plate_crop.size > 0:
                            crop_file = crop_output_dir / f"plate_t{trk.track_id}_f{frame_number}.jpg"
                            cv2.imwrite(str(crop_file), plate_crop)
                            crop_saved_path = str(crop_file)
                        break

            events.append({
                "tracking_code": trk.tracking_code,
                "vehicle_type": trk.vehicle_type,
                "plate_number": plate_text,
                "plate_confidence": plate_conf,
                "make": trk.make if self.enable_attributes else "Unknown",
                "model": trk.model if self.enable_attributes else "Unknown",
                "color": trk.color if self.enable_attributes else "Unknown",
                "confidence": round(trk.confidence, 3),
                "bbox": list(trk.bbox),
                "frame_number": frame_number,
                "video_timestamp_sec": round(timestamp_sec, 2),
                "dwell_seconds": round(trk.dwell_seconds, 2),
                "crop_path": crop_saved_path,
            })

        annotated_frame = draw_vehicle_annotations(frame, tracks, plate_overlays)
        return annotated_frame, events
