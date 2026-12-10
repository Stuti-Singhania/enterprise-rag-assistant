"""SQLAlchemy database configuration and session management."""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    sessionmaker,
)

from backend.app.core.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""

    pass


def create_database_engine(database_url: str):
    """Create a database engine with SQLite-compatible settings."""

    url = make_url(database_url)

    connect_args = {}

    if url.get_backend_name() == "sqlite":
        connect_args = {"check_same_thread": False}

    return create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )


engine = create_database_engine(settings.database_url)


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    """Provide a database session and close it after use."""

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()


def initialize_database() -> None:
    """Create database tables registered with the ORM."""

    from backend.app.models.user import User
    from backend.app.models.llm_usage import LLMUsage  # noqa: F401

    Base.metadata.create_all(bind=engine)
