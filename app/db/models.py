"""SQLAlchemy models — the durable state of the whole system.

Everything the workflow needs to resume after a crash lives here: procurement
state, per-supplier conversation state, every email in both directions, the
task queue, and an append-only audit log.

Timestamp convention: all datetimes are **naive UTC**. SQLite has no native
tz-aware type, and mixing aware/naive values is the classic source of silent
comparison bugs, so `utcnow()` is the only clock the application uses.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.domain.enums import (
    MessageDirection,
    ProcurementState,
    TaskKind,
    TaskStatus,
    ThreadState,
)


def utcnow() -> dt.datetime:
    """Naive UTC 'now' — the single clock used across the application."""
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class JSONMixin:
    """Helpers for the TEXT columns that hold JSON payloads."""

    @staticmethod
    def _dump(value: Any) -> str:
        return json.dumps(value, default=str, sort_keys=True)

    @staticmethod
    def _load(raw: str | None) -> Any:
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None


# ---------------------------------------------------------------------------
# Supplier master data
# ---------------------------------------------------------------------------


class Supplier(Base, JSONMixin):
    __tablename__ = "suppliers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    contact_email: Mapped[str] = mapped_column(String(320), index=True)
    contact_name: Mapped[str | None] = mapped_column(String(200), nullable=True)

    # Comma-free JSON list, e.g. ["Shankar-6", "MCU-5"]
    cotton_grades_json: Mapped[str] = mapped_column(Text, default="[]")

    # 0.0 - 1.0, from historical delivery/quality records
    historical_performance: Mapped[float] = mapped_column(Float, default=0.5)
    moq_tonnes: Mapped[float] = mapped_column(Float, default=0.0)
    payment_terms: Mapped[str] = mapped_column(String(120), default="Net 30")
    lead_time_days: Mapped[int] = mapped_column(Integer, default=30)
    location: Mapped[str] = mapped_column(String(200), default="")
    active: Mapped[bool] = mapped_column(Boolean, default=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    @property
    def cotton_grades(self) -> list[str]:
        return self._load(self.cotton_grades_json) or []

    @cotton_grades.setter
    def cotton_grades(self, grades: list[str]) -> None:
        self.cotton_grades_json = self._dump(grades)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Supplier {self.code} {self.name!r}>"


# ---------------------------------------------------------------------------
# Procurement request
# ---------------------------------------------------------------------------


class Procurement(Base, JSONMixin):
    __tablename__ = "procurements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reference: Mapped[str] = mapped_column(String(32), unique=True, index=True)

    requester: Mapped[str] = mapped_column(String(200), default="Production Manager")
    material: Mapped[str] = mapped_column(String(120), default="Cotton")
    grade: Mapped[str | None] = mapped_column(String(120), nullable=True)
    quantity_tonnes: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(20), default="tonnes")

    target_price_per_tonne: Mapped[float | None] = mapped_column(Float, nullable=True)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    required_by: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    delivery_location: Mapped[str] = mapped_column(String(200), default="")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Allow the award to be split across suppliers when no single supplier can
    # cover the full quantity.
    allow_split_award: Mapped[bool] = mapped_column(Boolean, default=True)

    state: Mapped[str] = mapped_column(
        String(40), default=ProcurementState.DRAFT.value, index=True
    )
    negotiation_round: Mapped[int] = mapped_column(Integer, default=0)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )
    completed_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)

    threads: Mapped[list["SupplierThread"]] = relationship(
        back_populates="procurement", cascade="all, delete-orphan"
    )
    purchase_orders: Mapped[list["PurchaseOrder"]] = relationship(
        back_populates="procurement", cascade="all, delete-orphan"
    )

    @property
    def procurement_state(self) -> ProcurementState:
        return ProcurementState(self.state)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Procurement {self.reference} {self.state}>"


# ---------------------------------------------------------------------------
# One conversation thread per (procurement, supplier)
# ---------------------------------------------------------------------------


class SupplierThread(Base, JSONMixin):
    __tablename__ = "supplier_threads"
    __table_args__ = (
        UniqueConstraint("procurement_id", "supplier_id", name="uq_thread_proc_supplier"),
        # The token embedded in outbound subjects; how we re-attach a reply that
        # arrives from an unexpected address.
        Index("ix_thread_token", "thread_token", unique=True),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    procurement_id: Mapped[int] = mapped_column(
        ForeignKey("procurements.id", ondelete="CASCADE"), index=True
    )
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id"), index=True)

    thread_token: Mapped[str] = mapped_column(String(40))
    state: Mapped[str] = mapped_column(String(40), default=ThreadState.PENDING.value)

    # RFC 5322 Message-ID of our last outbound mail — used for In-Reply-To /
    # References so real mail clients thread correctly.
    last_outbound_message_id: Mapped[str | None] = mapped_column(String(320), nullable=True)

    # Every address we have accepted mail from for this thread (the supplier may
    # reply from a colleague's mailbox).
    known_addresses_json: Mapped[str] = mapped_column(Text, default="[]")

    match_score: Mapped[float] = mapped_column(Float, default=0.0)
    match_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    reminder_sent: Mapped[bool] = mapped_column(Boolean, default=False)
    negotiation_rounds: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )

    procurement: Mapped[Procurement] = relationship(back_populates="threads")
    supplier: Mapped[Supplier] = relationship()
    quotes: Mapped[list["Quote"]] = relationship(
        back_populates="thread", cascade="all, delete-orphan"
    )
    messages: Mapped[list["EmailMessage"]] = relationship(
        back_populates="thread", cascade="all, delete-orphan"
    )

    @property
    def thread_state(self) -> ThreadState:
        return ThreadState(self.state)

    @property
    def known_addresses(self) -> list[str]:
        return self._load(self.known_addresses_json) or []

    def remember_address(self, address: str) -> None:
        address = address.strip().lower()
        known = self.known_addresses
        if address and address not in known:
            known.append(address)
            self.known_addresses_json = self._dump(known)

    def latest_quote(self) -> "Quote | None":
        if not self.quotes:
            return None
        return max(self.quotes, key=lambda q: (q.round_number, q.id))


# ---------------------------------------------------------------------------
# Structured quote extracted from a supplier reply
# ---------------------------------------------------------------------------


class Quote(Base, JSONMixin):
    __tablename__ = "quotes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    thread_id: Mapped[int] = mapped_column(
        ForeignKey("supplier_threads.id", ondelete="CASCADE"), index=True
    )
    source_message_id: Mapped[int | None] = mapped_column(
        ForeignKey("email_messages.id"), nullable=True
    )

    # 0 = response to the original RFQ, 1+ = post-negotiation revisions.
    round_number: Mapped[int] = mapped_column(Integer, default=0)

    price_per_tonne: Mapped[float | None] = mapped_column(Float, nullable=True)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    quantity_tonnes: Mapped[float | None] = mapped_column(Float, nullable=True)
    lead_time_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    payment_terms: Mapped[str | None] = mapped_column(String(200), nullable=True)
    moq_tonnes: Mapped[float | None] = mapped_column(Float, nullable=True)
    grade: Mapped[str | None] = mapped_column(String(120), nullable=True)
    valid_until: Mapped[str | None] = mapped_column(String(80), nullable=True)

    # 0.0 - 1.0 self-reported by the extraction agent; low confidence or missing
    # required fields route the quote to a clarification email instead of ranking.
    extraction_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    missing_fields_json: Mapped[str] = mapped_column(Text, default="[]")
    extraction_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    extracted_by: Mapped[str] = mapped_column(String(40), default="llm")

    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    score_breakdown_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    superseded: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    thread: Mapped[SupplierThread] = relationship(back_populates="quotes")

    @property
    def missing_fields(self) -> list[str]:
        return self._load(self.missing_fields_json) or []

    @missing_fields.setter
    def missing_fields(self, fields: list[str]) -> None:
        self.missing_fields_json = self._dump(fields)

    @property
    def score_breakdown(self) -> dict[str, Any]:
        return self._load(self.score_breakdown_json) or {}

    @score_breakdown.setter
    def score_breakdown(self, data: dict[str, Any]) -> None:
        self.score_breakdown_json = self._dump(data)

    @property
    def is_complete(self) -> bool:
        """A quote is rankable only when the commercially essential fields are present."""
        return (
            self.price_per_tonne is not None
            and self.quantity_tonnes is not None
            and self.lead_time_days is not None
        )


# ---------------------------------------------------------------------------
# Email log (both directions) — also the idempotency ledger
# ---------------------------------------------------------------------------


class EmailMessage(Base, JSONMixin):
    __tablename__ = "email_messages"
    __table_args__ = (
        # Duplicate inbound delivery is a no-op: the second insert violates this.
        UniqueConstraint("rfc_message_id", name="uq_email_rfc_message_id"),
        Index("ix_email_thread_created", "thread_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    thread_id: Mapped[int | None] = mapped_column(
        ForeignKey("supplier_threads.id", ondelete="CASCADE"), nullable=True, index=True
    )
    procurement_id: Mapped[int | None] = mapped_column(
        ForeignKey("procurements.id", ondelete="CASCADE"), nullable=True, index=True
    )

    direction: Mapped[str] = mapped_column(String(12))
    rfc_message_id: Mapped[str] = mapped_column(String(320))
    in_reply_to: Mapped[str | None] = mapped_column(String(320), nullable=True)

    from_address: Mapped[str] = mapped_column(String(320))
    to_address: Mapped[str] = mapped_column(String(320))
    subject: Mapped[str] = mapped_column(Text, default="")
    body: Mapped[str] = mapped_column(Text, default="")

    # [{"filename": ..., "content_type": ..., "extracted_text": ...}]
    attachments_json: Mapped[str] = mapped_column(Text, default="[]")

    # Set for outbound mail so a retry of the same logical send is a no-op.
    idempotency_key: Mapped[str | None] = mapped_column(
        String(120), nullable=True, unique=True
    )
    purpose: Mapped[str | None] = mapped_column(String(60), nullable=True)

    processed: Mapped[bool] = mapped_column(Boolean, default=False)
    processing_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow, index=True)

    thread: Mapped[SupplierThread | None] = relationship(back_populates="messages")

    @property
    def attachments(self) -> list[dict[str, Any]]:
        return self._load(self.attachments_json) or []

    @attachments.setter
    def attachments(self, items: list[dict[str, Any]]) -> None:
        self.attachments_json = self._dump(items)

    @property
    def message_direction(self) -> MessageDirection:
        return MessageDirection(self.direction)


# ---------------------------------------------------------------------------
# Purchase order
# ---------------------------------------------------------------------------


class PurchaseOrder(Base, JSONMixin):
    __tablename__ = "purchase_orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    po_number: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    procurement_id: Mapped[int] = mapped_column(
        ForeignKey("procurements.id", ondelete="CASCADE"), index=True
    )
    thread_id: Mapped[int] = mapped_column(ForeignKey("supplier_threads.id"), index=True)
    quote_id: Mapped[int] = mapped_column(ForeignKey("quotes.id"))

    quantity_tonnes: Mapped[float] = mapped_column(Float)
    price_per_tonne: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    total_value: Mapped[float] = mapped_column(Float)
    lead_time_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    payment_terms: Mapped[str | None] = mapped_column(String(200), nullable=True)
    delivery_location: Mapped[str] = mapped_column(String(200), default="")

    status: Mapped[str] = mapped_column(String(30), default="issued")  # issued|confirmed|rejected
    confirmed_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    procurement: Mapped[Procurement] = relationship(back_populates="purchase_orders")
    thread: Mapped[SupplierThread] = relationship()


# ---------------------------------------------------------------------------
# Durable task queue
# ---------------------------------------------------------------------------


class WorkflowTask(Base, JSONMixin):
    __tablename__ = "workflow_tasks"
    __table_args__ = (
        # The scheduling idempotency guard: enqueueing the same logical step
        # twice is a no-op rather than a duplicate email.
        UniqueConstraint("idempotency_key", name="uq_task_idempotency_key"),
        Index("ix_task_claimable", "status", "run_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    procurement_id: Mapped[int | None] = mapped_column(
        ForeignKey("procurements.id", ondelete="CASCADE"), nullable=True, index=True
    )
    kind: Mapped[str] = mapped_column(String(40), index=True)
    payload_json: Mapped[str] = mapped_column(Text, default="{}")

    status: Mapped[str] = mapped_column(
        String(20), default=TaskStatus.PENDING.value, index=True
    )
    run_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=5)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    idempotency_key: Mapped[str | None] = mapped_column(String(160), nullable=True)

    # Crash recovery: a task whose lease expires while RUNNING is re-claimable.
    lease_owner: Mapped[str | None] = mapped_column(String(80), nullable=True)
    lease_expires_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )

    @property
    def payload(self) -> dict[str, Any]:
        return self._load(self.payload_json) or {}

    @payload.setter
    def payload(self, data: dict[str, Any]) -> None:
        self.payload_json = self._dump(data)

    @property
    def task_kind(self) -> TaskKind:
        return TaskKind(self.kind)

    @property
    def task_status(self) -> TaskStatus:
        return TaskStatus(self.status)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<WorkflowTask {self.id} {self.kind} {self.status} attempts={self.attempts}>"


# ---------------------------------------------------------------------------
# Append-only audit log
# ---------------------------------------------------------------------------


class AuditEvent(Base, JSONMixin):
    __tablename__ = "audit_events"
    __table_args__ = (Index("ix_audit_proc_created", "procurement_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    procurement_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    thread_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    actor: Mapped[str] = mapped_column(String(60), default="system")
    action: Mapped[str] = mapped_column(String(80), index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    detail_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow, index=True)

    @property
    def detail(self) -> dict[str, Any]:
        return self._load(self.detail_json) or {}
