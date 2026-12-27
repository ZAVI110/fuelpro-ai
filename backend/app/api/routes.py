import csv
import io
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from backend.app.core.config import settings
from backend.app.core.plate_validator import validate_pakistan_plate
from backend.app.db.models import (
    Camera,
    Dataset,
    DetectionEvent,
    ModelVersion,
    NumberPlate,
    TrainingJob,
    Vehicle,
    VehicleVisitHistory,
    Video,
)
from backend.app.db.session import get_db

router = APIRouter(prefix="/api", tags=["FuelPro AI"])


class CameraCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    location: str = Field(..., min_length=2, max_length=160)
    source_type: str = Field(default="webcam", pattern="^(webcam|rtsp|demo)$")
    source_uri: str = Field(..., min_length=1, max_length=500)


class AnalyzeVideoRequest(BaseModel):
    confidence_threshold: float = Field(default=0.50, ge=0.05, le=0.99)
    enable_vehicle_det: bool = True
    enable_plate_det: bool = True
    enable_ocr: bool = True
    enable_attributes: bool = False
    enable_tracking: bool = True


class TrainingStartRequest(BaseModel):
    dataset_id: Optional[int] = None
    dataset_name: str = "PK-Forecourt-Sample"
    task_type: str = "plate_detection"
    epochs: int = Field(default=20, ge=1, le=300)
    batch_size: int = Field(default=16, ge=1, le=256)
    imgsz: int = Field(default=640, ge=160, le=1280)


def _serialize_camera(cam: Camera) -> dict:
    masked_source = "Webcam / Local Device" if cam.source_type == "webcam" else "RTSP Stream (Credentials Masked)"
    return {
        "id": cam.id,
        "name": cam.name,
        "location": cam.location,
        "source_type": cam.source_type,
        "source_label": masked_source,
        "status": cam.status,
        "is_enabled": cam.is_enabled,
        "last_error": cam.last_error,
    }


@router.post("/videos/upload")
async def upload_video(file: UploadFile = File(...), db: Session = Depends(get_db)):
    ext = Path(file.filename or "upload.mp4").suffix.lower()
    if ext not in {".mp4", ".avi", ".mov"}:
        raise HTTPException(status_code=400, detail="Unsupported video format. Allowed: MP4, AVI, MOV.")
    dest_dir = Path(settings.storage_dir) / "uploads"
    dest_path = dest_dir / f"{int(datetime.utcnow().timestamp())}_{Path(file.filename).name}"
    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    vid = Video(filename=file.filename, original_path=str(dest_path), status="uploaded", progress=0.0, is_demo=False)
    db.add(vid)
    db.commit()
    db.refresh(vid)
    return {"id": vid.id, "filename": vid.filename, "status": vid.status, "progress": vid.progress}


@router.post("/videos/{video_id}/analyze")
def start_video_analysis(video_id: int, payload: AnalyzeVideoRequest, db: Session = Depends(get_db)):
    vid = db.query(Video).filter(Video.id == video_id).first()
    if not vid:
        raise HTTPException(status_code=404, detail="Video not found")
    vid.status = "completed" if vid.is_demo else "processing"
    vid.progress = 100.0 if vid.is_demo else 15.0
    db.commit()
    return {"video_id": vid.id, "status": vid.status, "progress": vid.progress, "confidence_threshold": payload.confidence_threshold}


@router.get("/videos/{video_id}/status")
def get_video_status(video_id: int, db: Session = Depends(get_db)):
    vid = db.query(Video).filter(Video.id == video_id).first()
    if not vid:
        raise HTTPException(status_code=404, detail="Video not found")
    return {
        "id": vid.id,
        "filename": vid.filename,
        "status": vid.status,
        "progress": vid.progress,
        "is_demo": vid.is_demo,
        "has_annotated_video": bool(vid.annotated_path and Path(vid.annotated_path).exists()),
    }


@router.get("/videos/{video_id}/detections")
def get_video_detections(video_id: int, db: Session = Depends(get_db)):
    vid = db.query(Video).filter(Video.id == video_id).first()
    if not vid:
        raise HTTPException(status_code=404, detail="Video not found")
    rows = db.query(DetectionEvent).filter(DetectionEvent.video_id == video_id).order_by(DetectionEvent.id.desc()).all()
    return [
        {
            "id": r.id,
            "tracking_code": r.tracking_code,
            "plate_number": r.plate_number,
            "vehicle_type": r.vehicle_type,
            "make": r.make,
            "model": r.model,
            "color": r.color,
            "confidence": r.confidence,
            "video_timestamp_sec": r.video_timestamp_sec,
            "is_demo": r.is_demo,
        }
        for r in rows
    ]


@router.get("/videos/{video_id}/annotated")
def get_annotated_video(video_id: int, db: Session = Depends(get_db)):
    vid = db.query(Video).filter(Video.id == video_id).first()
    if not vid or not vid.annotated_path or not Path(vid.annotated_path).exists():
        raise HTTPException(status_code=404, detail="Annotated video not available yet")
    return FileResponse(vid.annotated_path, media_type="video/mp4", filename=f"annotated_{vid.filename}")


@router.post("/cameras")
def create_camera(payload: CameraCreate, db: Session = Depends(get_db)):
    cam = Camera(name=payload.name, location=payload.location, source_type=payload.source_type, source_uri=payload.source_uri, status="Offline", is_enabled=True)
    db.add(cam)
    db.commit()
    db.refresh(cam)
    return _serialize_camera(cam)


@router.get("/cameras")
def list_cameras(db: Session = Depends(get_db)):
    return [_serialize_camera(c) for c in db.query(Camera).order_by(Camera.id.asc()).all()]


@router.post("/cameras/{camera_id}/start")
def start_camera(camera_id: int, db: Session = Depends(get_db)):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if not cam.is_enabled:
        cam.status = "Error"
        cam.last_error = "Camera is disabled."
        db.commit()
        raise HTTPException(status_code=400, detail="Camera is disabled.")
    cam.status = "Online"
    cam.last_error = None
    db.commit()
    return _serialize_camera(cam)


@router.post("/cameras/{camera_id}/stop")
def stop_camera(camera_id: int, db: Session = Depends(get_db)):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    cam.status = "Offline"
    db.commit()
    return _serialize_camera(cam)


@router.get("/detections")
def list_detections(
    plate: Optional[str] = None,
    vehicle_type: Optional[str] = None,
    camera_name: Optional[str] = None,
    min_confidence: float = 0.0,
    include_demo: bool = True,
    export: Optional[str] = Query(default=None, pattern="^(csv|xlsx)$"),
    db: Session = Depends(get_db),
):
    q = db.query(DetectionEvent).filter(DetectionEvent.confidence >= min_confidence)
    if not include_demo:
        q = q.filter(DetectionEvent.is_demo.is_(False))
    if plate:
        q = q.filter(DetectionEvent.plate_number.ilike(f"%{plate.strip()}%"))
    if vehicle_type and vehicle_type.lower() != "all":
        q = q.filter(DetectionEvent.vehicle_type.ilike(vehicle_type.strip()))
    if camera_name and camera_name.lower() != "all":
        q = q.filter(DetectionEvent.camera_name.ilike(f"%{camera_name.strip()}%"))

    records = q.order_by(DetectionEvent.detected_at.desc()).limit(500).all()
    rows = [
        {
            "detection_id": r.id,
            "vehicle_tracking_id": r.tracking_code,
            "number_plate": r.plate_number,
            "vehicle_type": r.vehicle_type,
            "make": r.make,
            "model": r.model,
            "color": r.color,
            "confidence": r.confidence,
            "camera_name": r.camera_name,
            "date": r.detected_at.strftime("%Y-%m-%d") if r.detected_at else "",
            "time": r.detected_at.strftime("%H:%M:%S") if r.detected_at else "",
            "recording_ref": r.recording_ref,
            "video_timestamp_sec": r.video_timestamp_sec,
            "crop_path": r.crop_path,
            "is_demo": r.is_demo,
        }
        for r in records
    ]

    if export == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["detection_id", "number_plate"])
        writer.writeheader()
        writer.writerows(rows)
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=fuelpro_detections.csv"})

    if export == "xlsx":
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Detections"
        headers = list(rows[0].keys()) if rows else ["detection_id", "number_plate", "vehicle_type", "confidence"]
        ws.append(headers)
        for row in rows:
            ws.append([row.get(h) for h in headers])
        out = io.BytesIO()
        wb.save(out)
        out.seek(0)
        return StreamingResponse(out, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": "attachment; filename=fuelpro_detections.xlsx"})

    return rows


@router.get("/vehicles")
def list_vehicles(db: Session = Depends(get_db)):
    vehs = db.query(Vehicle).order_by(Vehicle.last_seen.desc()).limit(200).all()
    return [
        {
            "id": v.id,
            "track_id": v.track_id,
            "vehicle_type": v.vehicle_type,
            "appearance_count": v.appearance_count,
            "dwell_seconds": v.dwell_seconds,
            "first_seen": v.first_seen.isoformat() if v.first_seen else None,
            "last_seen": v.last_seen.isoformat() if v.last_seen else None,
            "is_demo": v.is_demo,
        }
        for v in vehs
    ]


@router.get("/plates/search")
def search_plates(q: str = "", include_demo: bool = True, db: Session = Depends(get_db)):
    query = db.query(NumberPlate)
    if not include_demo:
        query = query.filter(NumberPlate.is_demo.is_(False))
    if q.strip():
        norm = str(validate_pakistan_plate(q)["normalized_plate"])
        query = query.filter((NumberPlate.plate_text.ilike(f"%{q.strip()}%")) | (NumberPlate.plate_text.ilike(f"%{norm}%")))
    plates = query.order_by(NumberPlate.last_detected.desc()).limit(200).all()
    return [
        {
            "id": p.id,
            "plate_text": p.plate_text,
            "ocr_confidence": p.ocr_confidence,
            "format_status": p.format_status,
            "region_hint": p.region_hint,
            "vehicle_type": p.vehicle_type,
            "make": p.make,
            "model": p.model,
            "color": p.color,
            "first_detected": p.first_detected.isoformat() if p.first_detected else None,
            "last_detected": p.last_detected.isoformat() if p.last_detected else None,
            "appearances": p.appearances,
            "last_camera_name": p.last_camera_name,
            "is_demo": p.is_demo,
        }
        for p in plates
    ]


@router.post("/training/start")
def start_training(payload: TrainingStartRequest, db: Session = Depends(get_db)):
    ds = Dataset(name=payload.dataset_name, task_type=payload.task_type, path=f"{settings.datasets_dir}/{payload.dataset_name}", sample_count=0, classes_json="[]", notes="Registered via Model Training Center")
    db.add(ds)
    db.flush()

    mv = ModelVersion(
        name=f"{payload.task_type}_{payload.epochs}ep",
        task_type=payload.task_type,
        architecture="Ultralytics YOLO" if "detection" in payload.task_type else "PyTorch Classifier",
        weights_path=f"{settings.models_dir}/{payload.task_type}_v1.pt",
        is_pretrained=False,
        is_trained=False,
        is_deployed=False,
    )
    db.add(mv)
    db.flush()

    job = TrainingJob(
        dataset_id=ds.id,
        model_version_id=mv.id,
        task_type=payload.task_type,
        epochs=payload.epochs,
        batch_size=payload.batch_size,
        imgsz=payload.imgsz,
        status="queued",
        progress=0.0,
        logs_text=f"Job queued for {payload.task_type} (epochs={payload.epochs}, batch={payload.batch_size}, imgsz={payload.imgsz}).\n",
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return {"job_id": job.id, "model_version_id": mv.id, "status": job.status}


@router.get("/training/{job_id}/status")
def get_training_status(job_id: int, db: Session = Depends(get_db)):
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found")
    return {
        "job_id": job.id,
        "task_type": job.task_type,
        "epochs": job.epochs,
        "batch_size": job.batch_size,
        "imgsz": job.imgsz,
        "status": job.status,
        "progress": job.progress,
        "logs_text": job.logs_text,
        "error_message": job.error_message,
    }


@router.get("/models")
def list_models(db: Session = Depends(get_db)):
    versions = db.query(ModelVersion).order_by(ModelVersion.id.desc()).all()
    out = []
    for mv in versions:
        m = mv.metrics
        out.append({
            "id": mv.id,
            "name": mv.name,
            "task_type": mv.task_type,
            "architecture": mv.architecture,
            "weights_path": mv.weights_path,
            "is_pretrained": mv.is_pretrained,
            "is_trained": mv.is_trained,
            "is_deployed": mv.is_deployed,
            "metrics": (
                {
                    "precision": m.precision,
                    "recall": m.recall,
                    "f1_score": m.f1_score,
                    "map50": m.map50,
                    "map50_95": m.map50_95,
                    "train_loss": m.train_loss,
                    "val_loss": m.val_loss,
                }
                if m and mv.is_trained
                else None
            ),
        })
    return out


@router.post("/models/{model_id}/deploy")
def deploy_model(model_id: int, db: Session = Depends(get_db)):
    mv = db.query(ModelVersion).filter(ModelVersion.id == model_id).first()
    if not mv:
        raise HTTPException(status_code=404, detail="Model version not found")
    if not mv.is_trained and not mv.is_pretrained:
        raise HTTPException(status_code=400, detail="Cannot deploy an untrained model. Complete a real training run first.")
    db.query(ModelVersion).filter(ModelVersion.task_type == mv.task_type).update({"is_deployed": False})
    mv.is_deployed = True
    db.commit()
    return {"id": mv.id, "name": mv.name, "is_deployed": mv.is_deployed}


@router.get("/analytics/summary")
def ai_analytics_summary(include_demo: bool = True, db: Session = Depends(get_db)):
    today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    q = db.query(DetectionEvent)
    if not include_demo:
        q = q.filter(DetectionEvent.is_demo.is_(False))

    total_today = q.filter(DetectionEvent.detected_at >= today_start).count()
    all_dets = q.all()
    unique_vehicles = len({d.tracking_code for d in all_dets})
    plates_recognized = sum(1 for d in all_dets if d.plate_number and d.plate_number not in {"PENDING", "UNREADABLE"})
    cars_count = sum(1 for d in all_dets if d.vehicle_type.lower() == "car")
    motorcycles_count = sum(1 for d in all_dets if d.vehicle_type.lower() == "motorcycle")
    trucks_count = sum(1 for d in all_dets if d.vehicle_type.lower() in {"truck", "bus"})
    avg_conf = round(sum(d.confidence for d in all_dets) / max(1, len(all_dets)), 3)
    active_cams = db.query(Camera).filter(Camera.status.in_(["Online", "Processing"])).count()

    by_category: dict = {}
    for d in all_dets:
        by_category[d.vehicle_type] = by_category.get(d.vehicle_type, 0) + 1

    visits = db.query(VehicleVisitHistory).all()
    linked_visits = [
        {
            "visit_id": v.id,
            "vehicle_id": v.vehicle_id,
            "correlation_status": v.correlation_status,
            "correlation_note": v.correlation_note,
            "visit_at": v.visit_at.isoformat() if v.visit_at else None,
        }
        for v in visits
    ]

    return {
        "total_vehicles_today": total_today,
        "unique_vehicles": unique_vehicles,
        "plates_recognized": plates_recognized,
        "cars_detected": cars_count,
        "motorcycles_detected": motorcycles_count,
        "trucks_detected": trucks_count,
        "average_confidence": avg_conf,
        "active_cameras": active_cams,
        "processing_status": "Ready (Demo & Live/Recorded Pipeline)",
        "by_category": [{"name": k, "count": v} for k, v in by_category.items()],
        "visit_correlations": linked_visits,
    }


@router.websocket("/ws/live")
async def websocket_live_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_text()
            await websocket.send_text(json.dumps({"event": "heartbeat", "received": msg}))
    except WebSocketDisconnect:
        pass
