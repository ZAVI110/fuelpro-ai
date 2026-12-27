from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "FuelPro AI"
    app_env: str = "development"
    secret_key: str = "dev-secret-key-change-me"
    database_url: str = "sqlite:///./fuelpro_ai.db"
    storage_dir: str = "backend/storage"
    models_dir: str = "models"
    datasets_dir: str = "datasets"
    default_vehicle_model: str = "yolo26n.pt"
    default_plate_model: str = "models/plate_detector_best.pt"
    enable_demo_mode: bool = True
    retention_days: int = 30
    default_confidence_threshold: float = 0.50

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

for folder in [
    Path(settings.storage_dir) / "uploads",
    Path(settings.storage_dir) / "annotated",
    Path(settings.storage_dir) / "crops",
    Path(settings.storage_dir) / "demo",
    Path(settings.models_dir),
    Path(settings.datasets_dir),
]:
    folder.mkdir(parents=True, exist_ok=True)
