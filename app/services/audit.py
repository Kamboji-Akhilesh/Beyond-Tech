"""Append-only audit trail.

Every state transition, email, model decision and failure is recorded here.
Two properties matter:

* it is never updated or deleted — corrections are new rows;
* it is written in the *same transaction* as the change it describes, so the
  log cannot drift from reality if the process dies mid-step.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AuditEvent

logger = logging.getLogger(__name__)


def record(
    session: Session,
    *,
    action: str,
    summary: str,
    procurement_id: int | None = None,
    thread_id: int | None = None,
    actor: str = "system",
    detail: dict[str, Any] | None = None,
) -> AuditEvent:
    """Add an audit row to the caller's open transaction (no commit here)."""
    event = AuditEvent(
        procurement_id=procurement_id,
        thread_id=thread_id,
        actor=actor,
        action=action,
        summary=summary,
        detail_json=AuditEvent._dump(detail) if detail else None,
    )
    session.add(event)
    logger.info(
        "[audit] proc=%s thread=%s %s :: %s",
        procurement_id,
        thread_id,
        action,
        summary,
    )
    return event


def timeline(
    session: Session, procurement_id: int, limit: int = 500
) -> list[AuditEvent]:
    """Chronological history of one procurement."""
    stmt = (
        select(AuditEvent)
        .where(AuditEvent.procurement_id == procurement_id)
        .order_by(AuditEvent.created_at.asc(), AuditEvent.id.asc())
        .limit(limit)
    )
    return list(session.execute(stmt).scalars())
