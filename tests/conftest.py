"""Shared pytest fixtures providing isolated SQLite DB and LangGraph checkpointer per test."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

import app.models  # noqa: F401
from app.agent.graph import reset_graph_cache
from app.config import get_settings
from app.database import Base, get_db
from app.main import app
from app.seed import seed_database


@pytest.fixture(autouse=True)
def isolated_checkpoint_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path, None, None]:
    """Isolate LangGraph SqliteSaver checkpoint storage to a temp DB per test."""
    checkpoint_file = tmp_path / "test_checkpoints.db"
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(checkpoint_file))
    get_settings.cache_clear()
    reset_graph_cache()
    try:
        yield checkpoint_file
    finally:
        reset_graph_cache()
        get_settings.cache_clear()


@pytest.fixture()
def db_session(tmp_path: Path) -> Generator[Session, None, None]:
    """Create a fresh SQLite database in tmp_path and seed it for each test."""
    db_file = tmp_path / "test_support.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    with TestingSessionLocal() as seed_db:
        seed_database(seed_db)

    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(db_session: Session) -> Generator[TestClient, None, None]:
    """Return a FastAPI TestClient wired to the isolated test SQLite session."""

    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
