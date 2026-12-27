from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.routes import router as api_router
from backend.app.core.config import settings
from backend.app.db.models import (
    Camera,
    DetectionEvent,
    FuelTransaction,
    ModelVersion,
    NumberPlate,
    Vehicle,
    VehicleVisitHistory,
    Video,
)
from backend.app.db.session import Base, SessionLocal, engine


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def seed_academic_demo_data() -> None:
    if not settings.enable_demo_mode:
        return
    db = SessionLocal()
    try:
        cutoff = utc_now() - timedelta(days=settings.retention_days)
        db.query(DetectionEvent).filter(
            DetectionEvent.is_demo.is_(False),
            DetectionEvent.detected_at < cutoff,
        ).delete(synchronize_session=False)

        if db.query(Camera).count() == 0:
            db.add_all([
                Camera(
                    name="Forecourt Cam 01",
                    location="Main Entry & Pump Island A",
                    source_type="demo",
                    source_uri="demo://cam01",
                    status="Online",
                    is_enabled=True,
                ),
                Camera(
                    name="Exit & Plate Cam 02",
                    location="South Exit Lane",
                    source_type="demo",
                    source_uri="demo://cam02",
                    status="Online",
                    is_enabled=True,
                ),
                Camera(
                    name="Local Webcam Feed",
                    location="Operator Workstation USB Cam",
                    source_type="webcam",
                    source_uri="0",
                    status="Offline",
                    is_enabled=True,
                ),
            ])

        if db.query(ModelVersion).count() == 0:
            db.add_all([
                ModelVersion(
                    name="YOLO Vehicle Detector (Pretrained Baseline)",
                    task_type="vehicle_detection",
                    architecture="Ultralytics YOLO",
                    weights_path=settings.default_vehicle_model,
                    is_pretrained=True,
                    is_trained=False,
                    is_deployed=True,
                ),
                ModelVersion(
                    name="PK Plate Detector (Awaiting Custom Dataset)",
                    task_type="plate_detection",
                    architecture="Ultralytics YOLO (Fine-Tune)",
                    weights_path="models/plate_detector_best.pt",
                    is_pretrained=False,
                    is_trained=False,
                    is_deployed=False,
                ),
            ])

        demo_vid = (
            db.query(Video)
            .filter(Video.filename == "sample_pk_forecourt_cctv.mp4", Video.is_demo.is_(True))
            .first()
        )
        if demo_vid is None and db.query(DetectionEvent).filter(DetectionEvent.is_demo.is_(True)).count() == 0:
            now = utc_now()
            demo_vid = Video(
                filename="sample_pk_forecourt_cctv.mp4",
                original_path="backend/storage/demo/sample_pk_forecourt_cctv.mp4",
                annotated_path=None,
                status="completed",
                progress=100.0,
                is_demo=True,
            )
            db.add(demo_vid)
            db.flush()

            v1 = Vehicle(
                track_id="DEMO-TRK-001",
                vehicle_type="car",
                first_seen=now - timedelta(minutes=25),
                last_seen=now - timedelta(minutes=22),
                dwell_seconds=180.0,
                appearance_count=2,
                is_demo=True,
            )
            v2 = Vehicle(
                track_id="DEMO-TRK-002",
                vehicle_type="motorcycle",
                first_seen=now - timedelta(minutes=12),
                last_seen=now - timedelta(minutes=11),
                dwell_seconds=60.0,
                appearance_count=1,
                is_demo=True,
            )
            db.add_all([v1, v2])
            db.flush()

            tx1 = FuelTransaction(
                receipt_code="TXN-90412",
                pump_number="Pump 02",
                fuel_type="Petrol (RON 92)",
                liters=28.5,
                amount_pkr=7410.0,
                plate_hint="ICT-482",
                transaction_at=now - timedelta(minutes=23),
            )
            db.add(tx1)
            db.flush()

            db.add_all([
                VehicleVisitHistory(
                    vehicle_id=v1.id,
                    fuel_transaction_id=tx1.id,
                    correlation_status="matched_transaction",
                    correlation_note="Matched Pump 02 transaction TXN-90412 within 2-minute window.",
                    visit_at=now - timedelta(minutes=23),
                ),
                VehicleVisitHistory(
                    vehicle_id=v2.id,
                    fuel_transaction_id=None,
                    correlation_status="unlinked_detection",
                    correlation_note="Detected on camera only; no linked fuel transaction recorded.",
                    visit_at=now - timedelta(minutes=11),
                ),
            ])

            if db.query(NumberPlate).filter(NumberPlate.plate_text == "ICT-482").first() is None:
                db.add(
                    NumberPlate(
                        plate_text="ICT-482",
                        raw_ocr_text="ICT 482",
                        ocr_confidence=0.94,
                        format_status="valid_pk_format",
                        region_hint="Islamabad (ICT)",
                        vehicle_type="car",
                        make="Unknown",
                        model="Unknown",
                        color="White",
                        first_detected=now - timedelta(days=2),
                        last_detected=now - timedelta(minutes=23),
                        appearances=3,
                        last_camera_name="Forecourt Cam 01",
                        is_demo=True,
                    )
                )
            if db.query(NumberPlate).filter(NumberPlate.plate_text == "KHI-719").first() is None:
                db.add(
                    NumberPlate(
                        plate_text="KHI-719",
                        raw_ocr_text="KHI-719",
                        ocr_confidence=0.89,
                        format_status="valid_pk_format",
                        region_hint="Sindh (Karachi)",
                        vehicle_type="motorcycle",
                        make="Unknown",
                        model="Unknown",
                        color="Black",
                        first_detected=now - timedelta(minutes=11),
                        last_detected=now - timedelta(minutes=11),
                        appearances=1,
                        last_camera_name="Forecourt Cam 01",
                        is_demo=True,
                    )
                )

            db.add_all([
                DetectionEvent(
                    vehicle_id=v1.id,
                    video_id=demo_vid.id,
                    tracking_code="001",
                    vehicle_type="car",
                    plate_number="ICT-482",
                    plate_confidence=0.94,
                    make="Unknown",
                    model="Unknown",
                    color="White",
                    confidence=0.96,
                    frame_number=120,
                    video_timestamp_sec=4.8,
                    camera_name="Forecourt Cam 01",
                    recording_ref="sample_pk_forecourt_cctv.mp4 [DEMO]",
                    is_demo=True,
                    detected_at=now - timedelta(minutes=23),
                ),
                DetectionEvent(
                    vehicle_id=v2.id,
                    video_id=demo_vid.id,
                    tracking_code="002",
                    vehicle_type="motorcycle",
                    plate_number="KHI-719",
                    plate_confidence=0.89,
                    make="Unknown",
                    model="Unknown",
                    color="Black",
                    confidence=0.91,
                    frame_number=410,
                    video_timestamp_sec=16.4,
                    camera_name="Forecourt Cam 01",
                    recording_ref="sample_pk_forecourt_cctv.mp4 [DEMO]",
                    is_demo=True,
                    detected_at=now - timedelta(minutes=11),
                ),
            ])

        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    seed_academic_demo_data()
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/")
def root():
    return {"status": "ok", "service": settings.app_name}
