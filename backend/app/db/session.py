from collections.abc import Generator
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from backend.app.core.config import settings


def _prepare_sqlite_dir(db_url: str) -> None:
    if not db_url.startswith("sqlite:///"):
        return
    raw_path = db_url.removeprefix("sqlite:///").split("?", 1)[0]
    if not raw_path or raw_path == ":memory:":
        return
    db_file = Path(raw_path)
    if not db_file.is_absolute():
        db_file = Path.cwd() / db_file
    db_file.parent.mkdir(parents=True, exist_ok=True)


_prepare_sqlite_dir(settings.database_url)

is_sqlite = settings.database_url.startswith("sqlite")
connect_args = {"check_same_thread": False} if is_sqlite else {}
engine_kwargs = {"connect_args": connect_args}
if not is_sqlite:
    engine_kwargs["pool_pre_ping"] = True

engine = create_engine(settings.database_url, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
