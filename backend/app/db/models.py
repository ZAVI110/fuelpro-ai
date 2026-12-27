from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship
from backend.app.db.session import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(80), unique=True, nullable=False, index=True)
    full_name = Column(String(120), nullable=False)
    role = Column(String(32), default="owner")
    password_hash = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utc_now)


class Camera(Base):
    __tablename__ = "cameras"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False, index=True)
    location = Column(String(160), nullable=False)
    source_type = Column(String(32), default="webcam")
    source_uri = Column(String(500), nullable=False)
    status = Column(String(32), default="Offline", index=True)
    is_enabled = Column(Boolean, default=True)
    last_error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    detections = relationship("DetectionEvent", back_populates="camera")


class Video(Base):
    __tablename__ = "videos"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    original_path = Column(String(500), nullable=False)
    annotated_path = Column(String(500), nullable=True)
    status = Column(String(32), default="uploaded", index=True)
    progress = Column(Float, default=0.0)
    duration_sec = Column(Float, default=0.0)
    fps = Column(Float, default=25.0)
    is_demo = Column(Boolean, default=False, index=True)
    created_at = Column(DateTime, default=utc_now)

    detections = relationship("DetectionEvent", back_populates="video")


class Vehicle(Base):
    __tablename__ = "vehicles"
    id = Column(Integer, primary_key=True, index=True)
    track_id = Column(String(64), nullable=False, index=True)
    vehicle_type = Column(String(64), default="car", index=True)
    first_seen = Column(DateTime, default=utc_now, index=True)
    last_seen = Column(DateTime, default=utc_now, index=True)
    dwell_seconds = Column(Float, default=0.0)
    appearance_count = Column(Integer, default=1)
    is_demo = Column(Boolean, default=False, index=True)

    attributes = relationship(
        "VehicleAttribute",
        back_populates="vehicle",
        uselist=False,
        cascade="all, delete-orphan",
    )
    detections = relationship(
        "DetectionEvent",
        back_populates="vehicle",
        cascade="all, delete-orphan",
    )
    visits = relationship(
        "VehicleVisitHistory",
        back_populates="vehicle",
        cascade="all, delete-orphan",
    )


class NumberPlate(Base):
    __tablename__ = "number_plates"
    id = Column(Integer, primary_key=True, index=True)
    plate_text = Column(String(32), unique=True, nullable=False, index=True)
    raw_ocr_text = Column(String(64), nullable=True)
    ocr_confidence = Column(Float, default=0.0)
    format_status = Column(String(32), default="custom_or_unverified")
    region_hint = Column(String(64), default="Unknown")
    vehicle_type = Column(String(64), default="Unknown")
    make = Column(String(64), default="Unknown")
    model = Column(String(64), default="Unknown")
    color = Column(String(32), default="Unknown")
    snapshot_path = Column(String(500), nullable=True)
    first_detected = Column(DateTime, default=utc_now)
    last_detected = Column(DateTime, default=utc_now, index=True)
    appearances = Column(Integer, default=1)
    last_camera_name = Column(String(120), default="Uploaded Recording")
    is_demo = Column(Boolean, default=False, index=True)


class VehicleAttribute(Base):
    __tablename__ = "vehicle_attributes"
    id = Column(Integer, primary_key=True, index=True)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=False, index=True)
    make = Column(String(64), default="Unknown")
    model = Column(String(64), default="Unknown")
    color = Column(String(32), default="Unknown")
    body_type = Column(String(64), default="Unknown")
    confidence = Column(Float, default=0.0)
    model_version_label = Column(String(120), default="Unclassified / Unknown")

    vehicle = relationship("Vehicle", back_populates="attributes")


class DetectionEvent(Base):
    __tablename__ = "detection_events"
    id = Column(Integer, primary_key=True, index=True)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=True, index=True)
    tracking_code = Column(String(32), nullable=False, index=True)
    vehicle_type = Column(String(64), nullable=False, index=True)
    plate_number = Column(String(32), default="PENDING", index=True)
    plate_confidence = Column(Float, default=0.0)
    make = Column(String(64), default="Unknown")
    model = Column(String(64), default="Unknown")
    color = Column(String(32), default="Unknown")
    confidence = Column(Float, nullable=False, index=True)
    bbox_json = Column(Text, nullable=True)
    frame_number = Column(Integer, default=0)
    video_timestamp_sec = Column(Float, default=0.0)
    crop_path = Column(String(500), nullable=True)
    camera_name = Column(String(120), default="Uploaded Recording", index=True)
    recording_ref = Column(String(255), default="N/A")
    is_demo = Column(Boolean, default=False, index=True)
    detected_at = Column(DateTime, default=utc_now, index=True)

    vehicle = relationship("Vehicle", back_populates="detections")
    camera = relationship("Camera", back_populates="detections")
    video = relationship("Video", back_populates="detections")

    __table_args__ = (
        Index("ix_detection_detected_plate", "detected_at", "plate_number"),
    )


class Dataset(Base):
    __tablename__ = "datasets"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(160), nullable=False, index=True)
    task_type = Column(String(64), nullable=False)
    path = Column(String(500), nullable=False)
    sample_count = Column(Integer, default=0)
    classes_json = Column(Text, default="[]")
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(160), nullable=False)
    task_type = Column(String(64), nullable=False, index=True)
    architecture = Column(String(120), nullable=False)
    weights_path = Column(String(500), nullable=False)
    is_pretrained = Column(Boolean, default=False)
    is_trained = Column(Boolean, default=False)
    is_deployed = Column(Boolean, default=False, index=True)
    created_at = Column(DateTime, default=utc_now)

    metrics = relationship("TrainingMetric", back_populates="model_version", uselist=False)


class TrainingJob(Base):
    __tablename__ = "training_jobs"
    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=True)
    task_type = Column(String(64), nullable=False)
    epochs = Column(Integer, default=20)
    batch_size = Column(Integer, default=16)
    imgsz = Column(Integer, default=640)
    status = Column(String(32), default="queued", index=True)
    progress = Column(Float, default=0.0)
    logs_text = Column(Text, default="")
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime, default=utc_now)
    completed_at = Column(DateTime, nullable=True)

    dataset = relationship("Dataset")
    model_version = relationship("ModelVersion")


class TrainingMetric(Base):
    __tablename__ = "training_metrics"
    id = Column(Integer, primary_key=True, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=False, index=True)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    map50 = Column(Float, nullable=True)
    map50_95 = Column(Float, nullable=True)
    train_loss = Column(Float, nullable=True)
    val_loss = Column(Float, nullable=True)
    confusion_matrix_json = Column(Text, nullable=True)
    recorded_at = Column(DateTime, default=utc_now)

    model_version = relationship("ModelVersion", back_populates="metrics")


class FuelTransaction(Base):
    __tablename__ = "fuel_transactions"
    id = Column(Integer, primary_key=True, index=True)
    receipt_code = Column(String(64), unique=True, nullable=False, index=True)
    pump_number = Column(String(32), nullable=False)
    fuel_type = Column(String(32), default="Petrol (RON 92)")
    liters = Column(Float, nullable=False)
    amount_pkr = Column(Float, nullable=False)
    plate_hint = Column(String(32), nullable=True)
    transaction_at = Column(DateTime, default=utc_now, index=True)


class VehicleVisitHistory(Base):
    __tablename__ = "vehicle_visit_history"
    id = Column(Integer, primary_key=True, index=True)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=False, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=True)
    fuel_transaction_id = Column(Integer, ForeignKey("fuel_transactions.id"), nullable=True)
    correlation_status = Column(String(48), default="unlinked_detection")
    correlation_note = Column(Text, default="No verified pump transaction matched.")
    visit_at = Column(DateTime, default=utc_now, index=True)

    vehicle = relationship("Vehicle", back_populates="visits")
    camera = relationship("Camera")
    fuel_transaction = relationship("FuelTransaction")
