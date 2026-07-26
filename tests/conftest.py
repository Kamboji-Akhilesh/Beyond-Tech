"""Test fixtures: every test gets an isolated database and mailbox."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """Point the app at a throwaway sqlite file and mailbox."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("MAILBOX_DIR", str(tmp_path / "mailbox"))
    monkeypatch.setenv("EMAIL_MODE", "mock")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("RFQ_DEADLINE_SECONDS", "3600")
    monkeypatch.setenv("RFQ_REMINDER_SECONDS", "1800")

    from app.db import base as db_base
    from app.settings import get_settings

    get_settings.cache_clear()
    db_base._reset_engine_for_tests()

    resolved = get_settings()
    db_base.init_db()

    yield resolved

    db_base._reset_engine_for_tests()
    get_settings.cache_clear()


@pytest.fixture()
def session_factory(settings):
    from app.db.base import get_session_factory

    return get_session_factory()


@pytest.fixture()
def engine(settings, session_factory):
    """A workflow engine wired to the temp DB, with worker threads NOT started.

    Tests drive it synchronously via `run_due_tasks()`, which makes assertions
    deterministic instead of racing a background thread.
    """
    from app.agents.llm import LLMGateway
    from app.workflow.engine import WorkflowEngine

    gateway = LLMGateway(settings)  # no API key -> deterministic fallbacks
    return WorkflowEngine(settings=settings, session_factory=session_factory, gateway=gateway)


@pytest.fixture()
def seeded_suppliers(session_factory):
    from app.services.suppliers import load_suppliers_from_file
    from app.settings import PROJECT_ROOT

    with session_factory() as session:
        count = load_suppliers_from_file(session, PROJECT_ROOT / "data" / "suppliers.json")
        session.commit()
    return count
