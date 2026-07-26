"""Database engine and session factory.

SQLite is the default store so the PoC runs with zero infrastructure. WAL mode
plus a busy timeout let the API thread, the worker thread and the inbox poller
write concurrently without `database is locked` errors. Swap `DATABASE_URL` for
Postgres and nothing else in the codebase needs to change — the task claim uses
a `SELECT ... UPDATE` guarded by a compare-and-swap rather than a SQLite-only
locking trick.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Base
from app.settings import PROJECT_ROOT, get_settings

_engine: Engine | None = None
_SessionFactory: sessionmaker[Session] | None = None


def _resolve_sqlite_path(url: str) -> str:
    """Make a relative sqlite path project-root relative, not cwd relative."""
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return url
    raw = url[len(prefix) :]
    if raw == ":memory:" or raw.startswith(":"):
        return url
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return prefix + str(path)


def get_engine() -> Engine:
    global _engine
    if _engine is not None:
        return _engine

    settings = get_settings()
    url = _resolve_sqlite_path(settings.database_url)
    is_sqlite = url.startswith("sqlite")

    _engine = create_engine(
        url,
        future=True,
        echo=False,
        connect_args={"check_same_thread": False, "timeout": 30} if is_sqlite else {},
    )

    if is_sqlite:

        @event.listens_for(_engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - driver hook
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.close()

    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(
            bind=get_engine(), expire_on_commit=False, future=True
        )
    return _SessionFactory


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on any exception."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """Create tables if they do not exist. Safe to call on every boot."""
    Base.metadata.create_all(bind=get_engine())


def reset_db() -> None:
    """Drop and recreate everything — used by tests and `scripts/reset.py`."""
    engine = get_engine()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def _reset_engine_for_tests() -> None:
    """Force re-creation of the engine after settings change (tests only)."""
    global _engine, _SessionFactory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionFactory = None
