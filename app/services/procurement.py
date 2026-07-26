"""Procurement facade used by the HTTP API and the demo scripts."""

from __future__ import annotations

import datetime as dt
import logging
import secrets
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import (
    AuditEvent,
    EmailMessage,
    Procurement,
    PurchaseOrder,
    Quote,
    SupplierThread,
    WorkflowTask,
    utcnow,
)
from app.domain.enums import ProcurementState, TaskKind
from app.services import audit
from app.workflow.engine import enqueue

logger = logging.getLogger(__name__)


def generate_reference(session: Session) -> str:
    """Human-friendly, collision-checked reference, e.g. PR-2026-4F2A."""
    year = utcnow().year
    for _ in range(10):
        reference = f"PR-{year}-{secrets.token_hex(2).upper()}"
        exists = session.execute(
            select(func.count()).select_from(Procurement).where(Procurement.reference == reference)
        ).scalar_one()
        if not exists:
            return reference
    raise RuntimeError("Could not allocate a unique procurement reference")


def create_procurement(
    session: Session,
    *,
    material: str = "Cotton",
    grade: str | None = None,
    quantity_tonnes: float,
    currency: str = "USD",
    target_price_per_tonne: float | None = None,
    required_by: dt.datetime | None = None,
    delivery_location: str = "",
    notes: str | None = None,
    requester: str = "Production Manager",
    allow_split_award: bool = True,
) -> Procurement:
    """Create a request and kick off the workflow.

    The `match_suppliers` task is enqueued in the same transaction, so a request
    is never persisted without the step that will act on it.
    """
    procurement = Procurement(
        reference=generate_reference(session),
        requester=requester,
        material=material,
        grade=grade,
        quantity_tonnes=quantity_tonnes,
        currency=currency,
        target_price_per_tonne=target_price_per_tonne,
        required_by=required_by,
        delivery_location=delivery_location,
        notes=notes,
        allow_split_award=allow_split_award,
        state=ProcurementState.DRAFT.value,
    )
    session.add(procurement)
    session.flush()

    audit.record(
        session,
        action="procurement.created",
        summary=(
            f"{procurement.reference}: {quantity_tonnes:g} tonnes of {material}"
            + (f" (grade {grade})" if grade else "")
        ),
        procurement_id=procurement.id,
        actor=requester,
        detail={
            "quantity_tonnes": quantity_tonnes,
            "target_price_per_tonne": target_price_per_tonne,
            "currency": currency,
            "required_by": required_by.isoformat() if required_by else None,
        },
    )

    enqueue(
        session,
        kind=TaskKind.MATCH_SUPPLIERS,
        procurement_id=procurement.id,
        idempotency_key=f"match:{procurement.id}",
    )

    return procurement


def cancel_procurement(session: Session, procurement: Procurement, reason: str) -> None:
    if procurement.procurement_state.is_terminal:
        return
    procurement.state = ProcurementState.CANCELLED.value
    procurement.failure_reason = reason
    procurement.completed_at = utcnow()

    session.execute(
        WorkflowTask.__table__.update()
        .where(
            WorkflowTask.procurement_id == procurement.id,
            WorkflowTask.status.in_(["pending", "failed"]),
        )
        .values(status="cancelled", updated_at=utcnow())
    )

    audit.record(
        session,
        action="procurement.cancelled",
        summary=reason,
        procurement_id=procurement.id,
        actor="user",
    )


# ---------------------------------------------------------------------------
# read models
# ---------------------------------------------------------------------------


def procurement_detail(session: Session, procurement: Procurement) -> dict[str, Any]:
    """Full nested view: threads, quotes, POs and progress counters."""
    threads = []
    for thread in sorted(procurement.threads, key=lambda t: -t.match_score):
        quotes = [
            {
                "id": q.id,
                "round": q.round_number,
                "price_per_tonne": q.price_per_tonne,
                "currency": q.currency,
                "quantity_tonnes": q.quantity_tonnes,
                "lead_time_days": q.lead_time_days,
                "payment_terms": q.payment_terms,
                "moq_tonnes": q.moq_tonnes,
                "score": q.score,
                "score_breakdown": q.score_breakdown,
                "extraction_confidence": q.extraction_confidence,
                "extracted_by": q.extracted_by,
                "missing_fields": q.missing_fields,
                "superseded": q.superseded,
                "created_at": q.created_at,
            }
            for q in sorted(thread.quotes, key=lambda q: (q.round_number, q.id))
        ]
        threads.append(
            {
                "id": thread.id,
                "supplier_code": thread.supplier.code,
                "supplier_name": thread.supplier.name,
                "contact_email": thread.supplier.contact_email,
                "state": thread.state,
                "thread_token": thread.thread_token,
                "match_score": thread.match_score,
                "match_reason": thread.match_reason,
                "negotiation_rounds": thread.negotiation_rounds,
                "message_count": len(thread.messages),
                "quotes": quotes,
            }
        )

    orders = [
        {
            "po_number": po.po_number,
            "supplier_code": po.thread.supplier.code,
            "supplier_name": po.thread.supplier.name,
            "quantity_tonnes": po.quantity_tonnes,
            "price_per_tonne": po.price_per_tonne,
            "currency": po.currency,
            "total_value": po.total_value,
            "lead_time_days": po.lead_time_days,
            "payment_terms": po.payment_terms,
            "status": po.status,
            "confirmed_at": po.confirmed_at,
            "rejection_reason": po.rejection_reason,
        }
        for po in sorted(procurement.purchase_orders, key=lambda p: p.po_number)
    ]

    return {
        "id": procurement.id,
        "reference": procurement.reference,
        "state": procurement.state,
        "requester": procurement.requester,
        "material": procurement.material,
        "grade": procurement.grade,
        "quantity_tonnes": procurement.quantity_tonnes,
        "currency": procurement.currency,
        "target_price_per_tonne": procurement.target_price_per_tonne,
        "delivery_location": procurement.delivery_location,
        "required_by": procurement.required_by,
        "notes": procurement.notes,
        "negotiation_round": procurement.negotiation_round,
        "failure_reason": procurement.failure_reason,
        "created_at": procurement.created_at,
        "completed_at": procurement.completed_at,
        "threads": threads,
        "purchase_orders": orders,
        "totals": {
            "suppliers_contacted": len(procurement.threads),
            "quotes_received": sum(1 for t in procurement.threads if t.quotes),
            "quantity_awarded": sum(
                po.quantity_tonnes for po in procurement.purchase_orders if po.status != "rejected"
            ),
            "value_awarded": sum(
                po.total_value for po in procurement.purchase_orders if po.status != "rejected"
            ),
        },
    }


def procurement_summary(procurement: Procurement) -> dict[str, Any]:
    return {
        "id": procurement.id,
        "reference": procurement.reference,
        "state": procurement.state,
        "material": procurement.material,
        "grade": procurement.grade,
        "quantity_tonnes": procurement.quantity_tonnes,
        "currency": procurement.currency,
        "suppliers_contacted": len(procurement.threads),
        "created_at": procurement.created_at,
        "completed_at": procurement.completed_at,
    }


def thread_conversation(session: Session, thread: SupplierThread) -> list[dict[str, Any]]:
    """Full email history for one supplier, oldest first."""
    return [
        {
            "id": m.id,
            "direction": m.direction,
            "from": m.from_address,
            "to": m.to_address,
            "subject": m.subject,
            "body": m.body,
            "purpose": m.purpose,
            "attachments": [
                {"filename": a.get("filename"), "content_type": a.get("content_type")}
                for a in m.attachments
            ],
            "created_at": m.created_at,
        }
        for m in sorted(thread.messages, key=lambda m: (m.created_at, m.id))
    ]


def audit_timeline(session: Session, procurement_id: int) -> list[dict[str, Any]]:
    return [
        {
            "id": e.id,
            "at": e.created_at,
            "actor": e.actor,
            "action": e.action,
            "summary": e.summary,
            "detail": e.detail,
            "thread_id": e.thread_id,
        }
        for e in audit.timeline(session, procurement_id)
    ]


def task_snapshot(session: Session, procurement_id: int) -> list[dict[str, Any]]:
    """Queue state — the thing to look at when a workflow appears stuck."""
    stmt = (
        select(WorkflowTask)
        .where(WorkflowTask.procurement_id == procurement_id)
        .order_by(WorkflowTask.id.asc())
    )
    return [
        {
            "id": t.id,
            "kind": t.kind,
            "status": t.status,
            "run_at": t.run_at,
            "attempts": t.attempts,
            "max_attempts": t.max_attempts,
            "last_error": t.last_error,
            "payload": t.payload,
        }
        for t in session.execute(stmt).scalars()
    ]


def system_stats(session: Session) -> dict[str, Any]:
    def count(model, *conditions) -> int:
        stmt = select(func.count()).select_from(model)
        for condition in conditions:
            stmt = stmt.where(condition)
        return session.execute(stmt).scalar_one()

    by_state = dict(
        session.execute(
            select(Procurement.state, func.count()).group_by(Procurement.state)
        ).all()
    )
    tasks_by_status = dict(
        session.execute(
            select(WorkflowTask.status, func.count()).group_by(WorkflowTask.status)
        ).all()
    )

    return {
        "procurements": by_state,
        "tasks": tasks_by_status,
        "dead_tasks": count(WorkflowTask, WorkflowTask.status == "dead"),
        "emails_sent": count(EmailMessage, EmailMessage.direction == "outbound"),
        "emails_received": count(EmailMessage, EmailMessage.direction == "inbound"),
        "unmatched_emails": count(
            EmailMessage,
            EmailMessage.direction == "inbound",
            EmailMessage.thread_id.is_(None),
        ),
        "quotes": count(Quote),
        "purchase_orders": count(PurchaseOrder),
        "audit_events": count(AuditEvent),
    }
