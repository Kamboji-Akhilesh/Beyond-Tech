"""Workflow step handlers.

Every handler follows the same shape, because delivery is at-least-once:

    1. re-read state and return early if the step's effect is already visible
    2. perform the side effect (sending mail is idempotent per `idempotency_key`)
    3. mutate state and schedule the next steps

Side effects happen *before* the state mutation that would cause a retry to
skip them. A crash between the two therefore replays a send that the mailer
deduplicates, rather than silently dropping an email.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.agents.extractor import REQUIRED_QUOTE_FIELDS, ExtractionResult
from app.db.models import (
    EmailMessage,
    Procurement,
    PurchaseOrder,
    Quote,
    SupplierThread,
    WorkflowTask,
    utcnow,
)
from app.domain.enums import (
    MessageDirection,
    ProcurementState,
    ReplyIntent,
    TaskKind,
    TaskStatus,
    ThreadState,
)
from app.mail.models import InboundEmail
from app.mail.threading import extract_token, new_thread_token, strip_quoted_reply
from app.services import audit
from app.services.mailer import send_threaded_email
from app.services.ranking import Candidate, build_award_plan
from app.services.suppliers import match_suppliers
from app.workflow.engine import (
    PermanentTaskError,
    TaskContext,
    WorkflowEngine,
    enqueue,
    register,
)

logger = logging.getLogger(__name__)

# Thread states that mean "we are still waiting to hear from this supplier".
_AWAITING_STATES = {
    ThreadState.PENDING,
    ThreadState.RFQ_SENT,
    ThreadState.AWAITING_REPLY,
    ThreadState.REMINDED,
    ThreadState.CLARIFYING,
    ThreadState.NEGOTIATING,
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _deadline_text(seconds: int) -> str:
    """Human-readable absolute deadline for use in email bodies."""
    return (utcnow() + dt.timedelta(seconds=seconds)).strftime("%d %b %Y %H:%M UTC")


def _requirement_record(procurement: Procurement) -> dict[str, Any]:
    """The only facts the agents may state to a supplier."""
    return {
        "reference": procurement.reference,
        "material": procurement.material,
        "grade": procurement.grade,
        "quantity_tonnes": procurement.quantity_tonnes,
        "currency": procurement.currency,
        "delivery_location": procurement.delivery_location,
        "required_by": procurement.required_by.isoformat() if procurement.required_by else None,
        "notes": procurement.notes,
    }


def _set_state(session, procurement: Procurement, state: ProcurementState, reason: str = "") -> None:
    if procurement.state == state.value:
        return
    previous = procurement.state
    procurement.state = state.value

    if state.is_terminal:
        procurement.completed_at = utcnow()
        # Nothing further should fire for a closed procurement. Every handler
        # also guards on the terminal state, so this is housekeeping rather
        # than a correctness requirement - it just keeps the queue readable.
        session.execute(
            update(WorkflowTask)
            .where(
                WorkflowTask.procurement_id == procurement.id,
                WorkflowTask.status.in_(
                    [TaskStatus.PENDING.value, TaskStatus.FAILED.value]
                ),
            )
            .values(status=TaskStatus.CANCELLED.value, updated_at=utcnow())
        )

    audit.record(
        session,
        action="procurement.state_changed",
        summary=f"{previous} -> {state.value}" + (f" ({reason})" if reason else ""),
        procurement_id=procurement.id,
        actor="engine",
        detail={"from": previous, "to": state.value, "reason": reason},
    )


def _collection_complete(procurement: Procurement) -> bool:
    """True when no supplier is still expected to reply."""
    return not any(t.thread_state in _AWAITING_STATES for t in procurement.threads)


def _maybe_evaluate(session, procurement: Procurement) -> None:
    """Schedule evaluation as soon as every supplier has been accounted for."""
    if procurement.procurement_state.is_terminal:
        return
    if procurement.state in (
        ProcurementState.EVALUATING.value,
        ProcurementState.AWARDED.value,
        ProcurementState.PO_SENT.value,
    ):
        return
    if not _collection_complete(procurement):
        return

    enqueue(
        session,
        kind=TaskKind.EVALUATE_QUOTES,
        procurement_id=procurement.id,
        idempotency_key=f"evaluate:{procurement.id}:r{procurement.negotiation_round}",
    )


def _live_quotes(procurement: Procurement) -> list[tuple[SupplierThread, Quote]]:
    """The newest usable quote per supplier thread."""
    pairs: list[tuple[SupplierThread, Quote]] = []
    for thread in procurement.threads:
        if thread.thread_state in (ThreadState.DECLINED, ThreadState.NO_RESPONSE):
            continue
        quote = thread.latest_quote()
        if quote is not None and quote.is_complete:
            pairs.append((thread, quote))
    return pairs


def _to_candidates(pairs: list[tuple[SupplierThread, Quote]]) -> list[Candidate]:
    return [
        Candidate(
            thread_id=thread.id,
            supplier_code=thread.supplier.code,
            supplier_name=thread.supplier.name,
            quote_id=quote.id,
            price_per_tonne=float(quote.price_per_tonne),
            quantity_tonnes=float(quote.quantity_tonnes),
            lead_time_days=quote.lead_time_days,
            payment_terms=quote.payment_terms or thread.supplier.payment_terms,
            moq_tonnes=quote.moq_tonnes,
            historical_performance=thread.supplier.historical_performance,
            extraction_confidence=quote.extraction_confidence,
        )
        for thread, quote in pairs
    ]


# ---------------------------------------------------------------------------
# 1. match suppliers
# ---------------------------------------------------------------------------


@register(TaskKind.MATCH_SUPPLIERS)
def handle_match_suppliers(ctx: TaskContext) -> None:
    session = ctx.session
    procurement = session.get(Procurement, ctx.procurement_id)
    if procurement is None:
        raise PermanentTaskError(f"Procurement {ctx.procurement_id} no longer exists")

    existing_threads = list(
        session.execute(
            select(SupplierThread).where(SupplierThread.procurement_id == procurement.id)
        ).scalars()
    )

    if existing_threads:
        logger.info("%s already has threads; skipping match", procurement.reference)
    else:
        matches = match_suppliers(session, procurement)
        if not matches:
            _set_state(session, procurement, ProcurementState.FAILED, "no matching suppliers")
            procurement.failure_reason = (
                "No active supplier in the database can meet this requirement."
            )
            return

        for match in matches:
            thread = SupplierThread(
                procurement_id=procurement.id,
                supplier_id=match.supplier.id,
                thread_token=new_thread_token(),
                state=ThreadState.PENDING.value,
                match_score=match.score,
                match_reason=match.reason,
            )
            thread.remember_address(match.supplier.contact_email)
            session.add(thread)

        session.flush()
        audit.record(
            session,
            action="suppliers.matched",
            summary=f"Selected {len(matches)} suppliers for {procurement.reference}",
            procurement_id=procurement.id,
            actor="agent",
            detail={
                "suppliers": [
                    {"code": m.supplier.code, "score": m.score, "reason": m.reason}
                    for m in matches
                ]
            },
        )

    _set_state(session, procurement, ProcurementState.SUPPLIERS_MATCHED)

    # Re-read rather than using `procurement.threads`: the relationship was
    # loaded (empty) by the guard above and would not see the flushed inserts.
    threads = list(
        session.execute(
            select(SupplierThread).where(SupplierThread.procurement_id == procurement.id)
        ).scalars()
    )

    # Fan out: one RFQ per supplier, all dispatched in parallel by the worker.
    for thread in threads:
        enqueue(
            session,
            kind=TaskKind.SEND_RFQ,
            payload={"thread_id": thread.id},
            procurement_id=procurement.id,
            idempotency_key=f"send-rfq:{thread.id}",
        )

    settings = ctx.engine.settings
    enqueue(
        session,
        kind=TaskKind.RFQ_DEADLINE,
        procurement_id=procurement.id,
        delay_seconds=settings.rfq_deadline_seconds,
        idempotency_key=f"rfq-deadline:{procurement.id}:r0",
    )


# ---------------------------------------------------------------------------
# 2. send RFQ
# ---------------------------------------------------------------------------


@register(TaskKind.SEND_RFQ)
def handle_send_rfq(ctx: TaskContext) -> None:
    session = ctx.session
    engine = ctx.engine
    thread = session.get(SupplierThread, ctx.payload["thread_id"])
    if thread is None:
        raise PermanentTaskError(f"Thread {ctx.payload['thread_id']} no longer exists")

    if thread.thread_state is not ThreadState.PENDING:
        logger.info("RFQ for thread %s already dispatched", thread.id)
        return

    procurement = thread.procurement
    supplier = thread.supplier
    settings = engine.settings

    draft = engine.composer.rfq(
        supplier_name=supplier.contact_name or supplier.name,
        reference=procurement.reference,
        material=procurement.material,
        grade=procurement.grade,
        quantity=procurement.quantity_tonnes,
        currency=procurement.currency,
        delivery_location=procurement.delivery_location,
        required_by=procurement.required_by.strftime("%d %b %Y") if procurement.required_by else None,
        notes=procurement.notes,
        response_deadline=_deadline_text(settings.rfq_deadline_seconds),
    )

    # Side effect first: a crash after this replays into the mailer's dedupe.
    send_threaded_email(
        session=session,
        transport=engine.transport,
        settings=settings,
        thread_id=thread.id,
        draft=draft,
        purpose="rfq",
        idempotency_key=f"email:rfq:{thread.id}",
    )

    thread.state = ThreadState.AWAITING_REPLY.value
    _set_state(session, procurement, ProcurementState.RFQ_SENT)

    enqueue(
        session,
        kind=TaskKind.SUPPLIER_REMINDER,
        payload={"thread_id": thread.id},
        procurement_id=procurement.id,
        delay_seconds=settings.rfq_reminder_seconds,
        idempotency_key=f"reminder:{thread.id}",
    )


# ---------------------------------------------------------------------------
# 3. reminder
# ---------------------------------------------------------------------------


@register(TaskKind.SUPPLIER_REMINDER)
def handle_supplier_reminder(ctx: TaskContext) -> None:
    session = ctx.session
    engine = ctx.engine
    thread = session.get(SupplierThread, ctx.payload["thread_id"])
    if thread is None:
        return

    if thread.thread_state not in (ThreadState.RFQ_SENT, ThreadState.AWAITING_REPLY):
        logger.debug("No reminder needed for thread %s (%s)", thread.id, thread.state)
        return

    procurement = thread.procurement
    if procurement.procurement_state.is_terminal:
        return

    supplier = thread.supplier
    draft = engine.composer.reminder(
        supplier_name=supplier.contact_name or supplier.name,
        reference=procurement.reference,
        deadline=_deadline_text(engine.settings.rfq_deadline_seconds // 2),
    )

    send_threaded_email(
        session=session,
        transport=engine.transport,
        settings=engine.settings,
        thread_id=thread.id,
        draft=draft,
        purpose="reminder",
        idempotency_key=f"email:reminder:{thread.id}",
    )

    thread.state = ThreadState.REMINDED.value
    thread.reminder_sent = True


# ---------------------------------------------------------------------------
# 4. RFQ deadline
# ---------------------------------------------------------------------------


@register(TaskKind.RFQ_DEADLINE)
def handle_rfq_deadline(ctx: TaskContext) -> None:
    """Close the collection window: silent suppliers drop out of the evaluation."""
    session = ctx.session
    procurement = session.get(Procurement, ctx.procurement_id)
    if procurement is None or procurement.procurement_state.is_terminal:
        return
    if procurement.state in (ProcurementState.PO_SENT.value, ProcurementState.AWARDED.value):
        return

    silent: list[str] = []
    for thread in procurement.threads:
        if thread.thread_state in _AWAITING_STATES:
            thread.state = ThreadState.NO_RESPONSE.value
            silent.append(thread.supplier.code)

    if silent:
        audit.record(
            session,
            action="rfq.deadline_passed",
            summary=f"No reply from {len(silent)} supplier(s): {', '.join(silent)}",
            procurement_id=procurement.id,
            actor="engine",
            detail={"suppliers": silent},
        )

    enqueue(
        session,
        kind=TaskKind.EVALUATE_QUOTES,
        procurement_id=procurement.id,
        idempotency_key=f"evaluate:{procurement.id}:r{procurement.negotiation_round}",
    )


# ---------------------------------------------------------------------------
# 5. inbound email ingestion + processing
# ---------------------------------------------------------------------------


def ingest_inbound_email(engine: WorkflowEngine, message: InboundEmail) -> None:
    """Persist an inbound email exactly once and schedule it for processing.

    Called by the inbox poller, not the task worker. Deduplication is enforced
    by the unique index on `rfc_message_id`, so a mail server that delivers the
    same message twice — or an IMAP flag that failed to stick — is harmless.
    """
    with engine.session_factory() as session:
        row = EmailMessage(
            direction=MessageDirection.INBOUND.value,
            rfc_message_id=message.message_id or f"<generated-{utcnow().timestamp()}@local>",
            in_reply_to=message.in_reply_to,
            from_address=message.from_address,
            to_address=message.to_address,
            subject=message.subject,
            body=message.body,
            processed=False,
        )
        row.attachments = [a.summary() for a in message.attachments]
        session.add(row)

        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            logger.info(
                "Duplicate inbound message %s ignored", message.message_id
            )
            return

        email_id = row.id

    # Attach to a thread and queue processing.
    with engine.session_factory() as session:
        row = session.get(EmailMessage, email_id)
        thread = _resolve_thread(engine, session, row, message)

        if thread is None:
            audit.record(
                session,
                action="email.unmatched",
                summary=f"Could not attach inbound mail from {message.from_address} to a thread",
                actor="engine",
                detail={
                    "message_id": row.rfc_message_id,
                    "subject": row.subject,
                    "from": row.from_address,
                },
            )
            row.processing_error = "Unmatched: no open conversation identified"
            session.commit()
            logger.warning(
                "Inbound mail from %s parked for human review (subject=%r)",
                message.from_address,
                message.subject,
            )
            return

        row.thread_id = thread.id
        row.procurement_id = thread.procurement_id
        thread.remember_address(message.from_address)

        audit.record(
            session,
            action="email.received",
            summary=f"Inbound mail from {message.from_address} attached to {thread.supplier.code}",
            procurement_id=thread.procurement_id,
            thread_id=thread.id,
            actor="supplier",
            detail={"message_id": row.rfc_message_id, "subject": row.subject},
        )

        enqueue(
            session,
            kind=TaskKind.PROCESS_INBOUND,
            payload={"email_id": row.id},
            procurement_id=thread.procurement_id,
            idempotency_key=f"process-inbound:{row.id}",
        )
        session.commit()


def _resolve_thread(
    engine: WorkflowEngine, session, row: EmailMessage, message: InboundEmail
) -> SupplierThread | None:
    """Attach an inbound email to its conversation.

    Cheap deterministic signals first; the LLM identity agent only runs when
    they all fail, which is the "supplier replied from a different address with
    a fresh subject line" case.
    """
    # 1. thread token in the subject or body (survives address changes)
    token = extract_token(message.subject, message.body)
    if token:
        thread = session.execute(
            select(SupplierThread).where(SupplierThread.thread_token == token)
        ).scalar_one_or_none()
        if thread is not None:
            return thread
        logger.warning("Inbound mail carried unknown thread token %s", token)

    # 2. In-Reply-To / References against our own outbound Message-IDs
    reply_ids = [message.in_reply_to, *message.references]
    for candidate_id in [rid for rid in reply_ids if rid]:
        parent = session.execute(
            select(EmailMessage).where(
                EmailMessage.rfc_message_id == candidate_id,
                EmailMessage.direction == MessageDirection.OUTBOUND.value,
            )
        ).scalar_one_or_none()
        if parent is not None and parent.thread_id:
            return session.get(SupplierThread, parent.thread_id)

    # 3. sender address already known on exactly one open thread
    open_threads = _open_threads(session)
    sender = message.from_address.lower()
    by_address = [t for t in open_threads if sender in t.known_addresses]
    if len(by_address) == 1:
        return by_address[0]

    # 4. LLM identity resolution — conservative, parks the email if unsure
    if not open_threads:
        return None

    candidates = [
        {
            "thread_id": t.id,
            "supplier_name": t.supplier.name,
            "supplier_domain": t.supplier.contact_email.rpartition("@")[2],
            "rfq_reference": t.procurement.reference,
            "quantity_tonnes": t.procurement.quantity_tonnes,
            "grade": t.procurement.grade,
        }
        for t in open_threads
    ]
    match = engine.identity.resolve(
        from_address=message.from_address,
        subject=message.subject,
        body=message.body,
        candidates=candidates,
    )

    audit.record(
        session,
        action="email.identity_resolution",
        summary=(
            f"Identity agent matched thread {match.thread_id} "
            f"(confidence {match.confidence:.2f})"
            if match.thread_id
            else "Identity agent found no confident match"
        ),
        actor="agent",
        detail={
            "from": message.from_address,
            "thread_id": match.thread_id,
            "confidence": match.confidence,
            "reasoning": match.reasoning,
        },
    )

    if match.is_confident:
        return session.get(SupplierThread, match.thread_id)
    return None


def _open_threads(session) -> list[SupplierThread]:
    stmt = select(SupplierThread).join(Procurement).where(
        Procurement.state.notin_([s.value for s in ProcurementState if s.is_terminal])
    )
    return list(session.execute(stmt).scalars())


@register(TaskKind.PROCESS_INBOUND)
def handle_process_inbound(ctx: TaskContext) -> None:
    session = ctx.session
    engine = ctx.engine

    row = session.get(EmailMessage, ctx.payload["email_id"])
    if row is None:
        raise PermanentTaskError(f"Email {ctx.payload['email_id']} no longer exists")
    if row.processed:
        logger.info("Inbound email %s already processed", row.id)
        return
    if row.thread_id is None:
        raise PermanentTaskError("Inbound email is not attached to a thread")

    thread = session.get(SupplierThread, row.thread_id)
    procurement = thread.procurement

    attachment_notes = "; ".join(
        f"{a['filename']} ({a['content_type']})"
        + ("" if a.get("extracted_text") else " - no readable text")
        for a in row.attachments
    )

    combined = strip_quoted_reply(row.body)
    for attachment in row.attachments:
        if attachment.get("extracted_text"):
            combined += (
                f"\n\n--- attachment: {attachment['filename']} ---\n"
                f"{attachment['extracted_text']}"
            )

    result = engine.extractor.extract(
        email_text=combined,
        subject=row.subject,
        requested_quantity=procurement.quantity_tonnes,
        requested_grade=procurement.grade,
        currency=procurement.currency,
        conversation_summary=_conversation_summary(thread),
        attachment_notes=attachment_notes,
    )

    audit.record(
        session,
        action="reply.extracted",
        summary=(
            f"{thread.supplier.code}: intent={result.intent.value}, "
            f"confidence={result.confidence:.2f} ({result.extracted_by})"
        ),
        procurement_id=procurement.id,
        thread_id=thread.id,
        actor="agent",
        detail={
            "intent": result.intent.value,
            "price_per_tonne": result.price_per_tonne,
            "quantity_tonnes": result.quantity_tonnes,
            "lead_time_days": result.lead_time_days,
            "payment_terms": result.payment_terms,
            "moq_tonnes": result.moq_tonnes,
            "missing_fields": result.missing_fields,
            "confidence": result.confidence,
            "extracted_by": result.extracted_by,
            "notes": result.notes,
        },
    )

    dispatch = {
        ReplyIntent.QUOTE: _on_quote,
        ReplyIntent.REVISED_QUOTE: _on_quote,
        ReplyIntent.CLARIFICATION_QUESTION: _on_clarification,
        ReplyIntent.DECLINE: _on_decline,
        ReplyIntent.PO_CONFIRMATION: _on_po_confirmation,
        ReplyIntent.PO_REJECTION: _on_po_rejection,
    }
    handler = dispatch.get(result.intent, _on_unhandled)
    handler(ctx, thread, row, result)

    row.processed = True
    _maybe_evaluate(session, procurement)


def _conversation_summary(thread: SupplierThread, limit: int = 6) -> str:
    """Compact history so the extractor knows what round we are in."""
    recent = sorted(thread.messages, key=lambda m: (m.created_at, m.id))[-limit:]
    lines = []
    for message in recent:
        who = "us" if message.direction == MessageDirection.OUTBOUND.value else "supplier"
        body = " ".join(message.body.split())[:280]
        lines.append(f"[{who}] {message.subject}: {body}")
    return "\n".join(lines)


def _on_quote(ctx: TaskContext, thread: SupplierThread, row: EmailMessage, result: ExtractionResult) -> None:
    session = ctx.session
    engine = ctx.engine
    procurement = thread.procurement

    for existing in thread.quotes:
        existing.superseded = True

    quote = Quote(
        thread_id=thread.id,
        source_message_id=row.id,
        round_number=thread.negotiation_rounds,
        price_per_tonne=result.price_per_tonne,
        currency=result.currency or procurement.currency,
        quantity_tonnes=result.quantity_tonnes,
        lead_time_days=result.lead_time_days,
        payment_terms=result.payment_terms or thread.supplier.payment_terms,
        moq_tonnes=result.moq_tonnes if result.moq_tonnes is not None else thread.supplier.moq_tonnes,
        grade=result.grade or procurement.grade,
        valid_until=result.valid_until,
        extraction_confidence=result.confidence,
        extraction_notes=result.notes,
        extracted_by=result.extracted_by,
    )
    quote.missing_fields = result.missing_fields
    session.add(quote)
    session.flush()

    missing_required = [f for f in REQUIRED_QUOTE_FIELDS if getattr(quote, f) is None]

    if missing_required:
        # Incomplete quote: ask for the gaps rather than guessing or discarding.
        draft = engine.composer.missing_details_request(
            supplier_name=thread.supplier.contact_name or thread.supplier.name,
            reference=procurement.reference,
            missing=missing_required,
            deadline=_deadline_text(engine.settings.rfq_deadline_seconds),
        )
        send_threaded_email(
            session=session,
            transport=engine.transport,
            settings=engine.settings,
            thread_id=thread.id,
            draft=draft,
            purpose="missing_details",
            idempotency_key=f"email:missing:{quote.id}",
        )
        thread.state = ThreadState.CLARIFYING.value
        audit.record(
            session,
            action="quote.incomplete",
            summary=f"{thread.supplier.code} quote is missing {', '.join(missing_required)}",
            procurement_id=procurement.id,
            thread_id=thread.id,
            actor="agent",
            detail={"quote_id": quote.id, "missing": missing_required},
        )
        return

    thread.state = ThreadState.QUOTED.value

    shortfall = procurement.quantity_tonnes - (quote.quantity_tonnes or 0)
    summary = (
        f"{thread.supplier.code} quoted {quote.currency} {quote.price_per_tonne:,.2f}/t "
        f"for {quote.quantity_tonnes:g}t, {quote.lead_time_days}d lead time"
    )
    if shortfall > 1e-6:
        # Partial availability is a first-class outcome, not an error.
        summary += f" (partial: {shortfall:g}t short of the requirement)"

    audit.record(
        session,
        action="quote.recorded",
        summary=summary,
        procurement_id=procurement.id,
        thread_id=thread.id,
        actor="agent",
        detail={
            "quote_id": quote.id,
            "round": quote.round_number,
            "partial": shortfall > 1e-6,
            "shortfall_tonnes": max(0.0, shortfall),
        },
    )


def _on_clarification(ctx: TaskContext, thread: SupplierThread, row: EmailMessage, result: ExtractionResult) -> None:
    session = ctx.session
    engine = ctx.engine
    procurement = thread.procurement

    question = result.clarification_question or strip_quoted_reply(row.body)[:500]
    answer = engine.negotiator.answer_question(
        question=question, requirement=_requirement_record(procurement)
    )

    draft = engine.composer.clarification_answer(
        supplier_name=thread.supplier.contact_name or thread.supplier.name,
        reference=procurement.reference,
        question=question,
        answer=answer,
        deadline=_deadline_text(engine.settings.rfq_deadline_seconds),
    )
    send_threaded_email(
        session=session,
        transport=engine.transport,
        settings=engine.settings,
        thread_id=thread.id,
        draft=draft,
        purpose="clarification",
        idempotency_key=f"email:clarify:{row.id}",
    )

    thread.state = ThreadState.CLARIFYING.value
    audit.record(
        session,
        action="clarification.answered",
        summary=f"Answered a question from {thread.supplier.code}",
        procurement_id=procurement.id,
        thread_id=thread.id,
        actor="agent",
        detail={"question": question, "answer": answer},
    )


def _on_decline(ctx: TaskContext, thread: SupplierThread, row: EmailMessage, result: ExtractionResult) -> None:
    thread.state = ThreadState.DECLINED.value
    audit.record(
        ctx.session,
        action="supplier.declined",
        summary=f"{thread.supplier.code} declined to quote",
        procurement_id=thread.procurement_id,
        thread_id=thread.id,
        actor="supplier",
        detail={"reason": result.decline_reason},
    )


def _on_po_confirmation(ctx: TaskContext, thread: SupplierThread, row: EmailMessage, result: ExtractionResult) -> None:
    session = ctx.session
    procurement = thread.procurement

    orders = [po for po in procurement.purchase_orders if po.thread_id == thread.id]
    if not orders:
        logger.warning(
            "%s confirmed a PO but none is on file for this thread", thread.supplier.code
        )
        return

    for order in orders:
        if order.status != "confirmed":
            order.status = "confirmed"
            order.confirmed_at = utcnow()

    thread.state = ThreadState.PO_CONFIRMED.value
    audit.record(
        session,
        action="po.confirmed",
        summary=f"{thread.supplier.code} confirmed {', '.join(o.po_number for o in orders)}",
        procurement_id=procurement.id,
        thread_id=thread.id,
        actor="supplier",
    )

    _finalise_if_all_confirmed(ctx, procurement)


def _on_po_rejection(ctx: TaskContext, thread: SupplierThread, row: EmailMessage, result: ExtractionResult) -> None:
    session = ctx.session
    procurement = thread.procurement

    for order in procurement.purchase_orders:
        if order.thread_id == thread.id and order.status == "issued":
            order.status = "rejected"
            order.rejection_reason = result.decline_reason or "Supplier rejected the purchase order"

    thread.state = ThreadState.PO_REJECTED.value
    audit.record(
        session,
        action="po.rejected",
        summary=f"{thread.supplier.code} rejected the purchase order",
        procurement_id=procurement.id,
        thread_id=thread.id,
        actor="supplier",
        detail={"reason": result.decline_reason},
    )

    _reaward(ctx, procurement, exclude_thread_ids=[thread.id], reason="po_rejected")


def _on_unhandled(ctx: TaskContext, thread: SupplierThread, row: EmailMessage, result: ExtractionResult) -> None:
    audit.record(
        ctx.session,
        action="reply.no_action",
        summary=f"{thread.supplier.code} sent a message needing no action ({result.intent.value})",
        procurement_id=thread.procurement_id,
        thread_id=thread.id,
        actor="agent",
        detail={"intent": result.intent.value, "notes": result.notes},
    )


# ---------------------------------------------------------------------------
# 6. evaluate / negotiate
# ---------------------------------------------------------------------------


@register(TaskKind.EVALUATE_QUOTES)
def handle_evaluate_quotes(ctx: TaskContext) -> None:
    session = ctx.session
    engine = ctx.engine
    procurement = session.get(Procurement, ctx.procurement_id)
    if procurement is None or procurement.procurement_state.is_terminal:
        return
    if procurement.state in (ProcurementState.AWARDED.value, ProcurementState.PO_SENT.value):
        logger.info("%s already awarded; skipping evaluation", procurement.reference)
        return

    _set_state(session, procurement, ProcurementState.EVALUATING)

    pairs = _live_quotes(procurement)
    if not pairs:
        _set_state(session, procurement, ProcurementState.FAILED, "no usable quotes")
        procurement.failure_reason = (
            "No supplier returned a complete, usable quotation before the deadline."
        )
        audit.record(
            session,
            action="evaluation.no_quotes",
            summary="Procurement failed: no usable quotes received",
            procurement_id=procurement.id,
            actor="engine",
        )
        return

    candidates = _to_candidates(pairs)
    plan = build_award_plan(
        candidates, procurement.quantity_tonnes, allow_split=procurement.allow_split_award
    )

    # Persist scores so the ranking is auditable, not just a runtime artefact.
    for scored in plan.ranked:
        quote = session.get(Quote, scored.candidate.quote_id)
        if quote is not None:
            quote.score = scored.score
            quote.score_breakdown = {
                **scored.breakdown,
                "disqualified": scored.disqualified,
                "disqualification_reason": scored.disqualification_reason,
            }

    audit.record(
        session,
        action="quotes.ranked",
        summary=(
            f"Ranked {len(plan.ranked)} quote(s); leader "
            f"{plan.ranked[0].candidate.supplier_code} at score {plan.ranked[0].score:.4f}"
            if plan.ranked
            else "No quotes to rank"
        ),
        procurement_id=procurement.id,
        actor="agent",
        detail={
            "ranking": [
                {
                    "supplier": s.candidate.supplier_code,
                    "score": s.score,
                    "price_per_tonne": s.candidate.price_per_tonne,
                    "quantity_tonnes": s.candidate.quantity_tonnes,
                    "lead_time_days": s.candidate.lead_time_days,
                    "breakdown": s.breakdown,
                    "disqualified": s.disqualified,
                    "reason": s.disqualification_reason,
                }
                for s in plan.ranked
            ]
        },
    )

    if _should_negotiate(ctx, procurement, plan):
        return

    enqueue(
        session,
        kind=TaskKind.AWARD_AND_SEND_PO,
        payload={"award_round": 0, "exclude_thread_ids": []},
        procurement_id=procurement.id,
        idempotency_key=f"award:{procurement.id}:0",
    )


def _should_negotiate(ctx: TaskContext, procurement: Procurement, plan) -> bool:
    """Run one negotiation round if it is allowed and there is upside. """
    session = ctx.session
    engine = ctx.engine

    if procurement.negotiation_round >= engine.settings.max_negotiation_rounds:
        return False

    eligible = [s for s in plan.ranked if not s.disqualified]
    if not eligible:
        return False

    quote_dicts = [
        {
            "supplier_code": s.candidate.supplier_code,
            "supplier_name": s.candidate.supplier_name,
            "price_per_tonne": s.candidate.price_per_tonne,
            "quantity_tonnes": s.candidate.quantity_tonnes,
            "lead_time_days": s.candidate.lead_time_days,
            "payment_terms": s.candidate.payment_terms,
            "historical_performance": s.candidate.historical_performance,
            "score": s.score,
        }
        for s in eligible
    ]

    negotiation_plan = engine.negotiator.plan(
        quotes=quote_dicts,
        requested_quantity=procurement.quantity_tonnes,
        target_price=procurement.target_price_per_tonne,
        currency=procurement.currency,
        round_number=procurement.negotiation_round,
    )

    to_negotiate = negotiation_plan.to_negotiate()
    audit.record(
        session,
        action="negotiation.planned",
        summary=(
            f"Round {procurement.negotiation_round + 1}: counter-offering "
            f"{len(to_negotiate)} supplier(s) [{negotiation_plan.decided_by}]"
        ),
        procurement_id=procurement.id,
        actor="agent",
        detail={
            "strategy_note": negotiation_plan.strategy_note,
            "decisions": [
                {
                    "supplier": d.supplier_code,
                    "action": d.action,
                    "target_price": d.target_price_per_tonne,
                    "rationale": d.rationale,
                }
                for d in negotiation_plan.decisions
            ],
        },
    )

    if not to_negotiate:
        return False

    procurement.negotiation_round += 1
    _set_state(session, procurement, ProcurementState.NEGOTIATING)

    by_code = {s.candidate.supplier_code: s for s in eligible}
    for decision in to_negotiate:
        scored = by_code.get(decision.supplier_code)
        if scored is None:
            continue
        thread = session.get(SupplierThread, scored.candidate.thread_id)
        if thread is None:
            continue
        thread.state = ThreadState.NEGOTIATING.value
        thread.negotiation_rounds += 1

        enqueue(
            session,
            kind=TaskKind.SEND_NEGOTIATION,
            payload={
                "thread_id": thread.id,
                "current_price": scored.candidate.price_per_tonne,
                "target_price": decision.target_price_per_tonne,
                "rationale": decision.rationale,
                "round": procurement.negotiation_round,
            },
            procurement_id=procurement.id,
            idempotency_key=f"negotiate:{thread.id}:r{procurement.negotiation_round}",
        )

    # New collection window for the revised quotes.
    enqueue(
        session,
        kind=TaskKind.RFQ_DEADLINE,
        procurement_id=procurement.id,
        delay_seconds=engine.settings.rfq_deadline_seconds,
        idempotency_key=f"rfq-deadline:{procurement.id}:r{procurement.negotiation_round}",
    )
    return True


@register(TaskKind.SEND_NEGOTIATION)
def handle_send_negotiation(ctx: TaskContext) -> None:
    session = ctx.session
    engine = ctx.engine
    payload = ctx.payload

    thread = session.get(SupplierThread, payload["thread_id"])
    if thread is None:
        raise PermanentTaskError("Thread no longer exists")

    procurement = thread.procurement
    if procurement.procurement_state.is_terminal:
        return

    draft = engine.composer.negotiation(
        supplier_name=thread.supplier.contact_name or thread.supplier.name,
        reference=procurement.reference,
        current_price=float(payload["current_price"]),
        target_price=float(payload["target_price"]),
        currency=procurement.currency,
        quantity=procurement.quantity_tonnes,
        rationale=payload.get("rationale", ""),
        deadline=_deadline_text(engine.settings.rfq_deadline_seconds),
    )

    send_threaded_email(
        session=session,
        transport=engine.transport,
        settings=engine.settings,
        thread_id=thread.id,
        draft=draft,
        purpose="negotiation",
        idempotency_key=f"email:negotiate:{thread.id}:r{payload['round']}",
    )

    audit.record(
        session,
        action="negotiation.sent",
        summary=(
            f"Counter-offered {thread.supplier.code} at {procurement.currency} "
            f"{float(payload['target_price']):,.2f}/t (was {float(payload['current_price']):,.2f})"
        ),
        procurement_id=procurement.id,
        thread_id=thread.id,
        actor="agent",
        detail=payload,
    )


# ---------------------------------------------------------------------------
# 7. award + purchase order
# ---------------------------------------------------------------------------


@register(TaskKind.AWARD_AND_SEND_PO)
def handle_award_and_send_po(ctx: TaskContext) -> None:
    session = ctx.session
    engine = ctx.engine
    procurement = session.get(Procurement, ctx.procurement_id)
    if procurement is None or procurement.procurement_state.is_terminal:
        return

    award_round = int(ctx.payload.get("award_round", 0))
    excluded = set(ctx.payload.get("exclude_thread_ids") or [])

    pairs = [(t, q) for t, q in _live_quotes(procurement) if t.id not in excluded]
    if not pairs:
        _set_state(session, procurement, ProcurementState.FAILED, "no remaining suppliers")
        procurement.failure_reason = (
            "All shortlisted suppliers were exhausted without a confirmed purchase order."
        )
        return

    plan = build_award_plan(
        _to_candidates(pairs),
        procurement.quantity_tonnes,
        allow_split=procurement.allow_split_award,
    )
    if not plan.has_award:
        _set_state(session, procurement, ProcurementState.FAILED, "no awardable quote")
        procurement.failure_reason = "; ".join(plan.notes) or "No awardable quote."
        return

    _set_state(session, procurement, ProcurementState.AWARDED)

    awarded_thread_ids: list[int] = []
    for index, allocation in enumerate(plan.allocations, start=1):
        po_number = f"PO-{procurement.reference}-R{award_round}-{index:02d}"
        thread = session.get(SupplierThread, allocation.thread_id)
        quote = session.get(Quote, allocation.quote_id)
        awarded_thread_ids.append(thread.id)

        order = session.execute(
            select(PurchaseOrder).where(PurchaseOrder.po_number == po_number)
        ).scalar_one_or_none()

        if order is None:
            order = PurchaseOrder(
                po_number=po_number,
                procurement_id=procurement.id,
                thread_id=thread.id,
                quote_id=quote.id,
                quantity_tonnes=allocation.quantity_tonnes,
                price_per_tonne=allocation.price_per_tonne,
                currency=quote.currency,
                total_value=allocation.total_value,
                lead_time_days=quote.lead_time_days,
                payment_terms=quote.payment_terms,
                delivery_location=procurement.delivery_location,
                status="issued",
            )
            session.add(order)
            session.flush()

        draft = engine.composer.purchase_order(
            supplier_name=thread.supplier.contact_name or thread.supplier.name,
            po_number=po_number,
            reference=procurement.reference,
            material=procurement.material,
            grade=quote.grade or procurement.grade,
            quantity=allocation.quantity_tonnes,
            price_per_tonne=allocation.price_per_tonne,
            currency=order.currency,
            total_value=allocation.total_value,
            lead_time_days=order.lead_time_days,
            payment_terms=order.payment_terms,
            delivery_location=procurement.delivery_location,
            confirmation_deadline=_deadline_text(
                engine.settings.po_confirmation_deadline_seconds
            ),
        )

        send_threaded_email(
            session=session,
            transport=engine.transport,
            settings=engine.settings,
            thread_id=thread.id,
            draft=draft,
            purpose="purchase_order",
            idempotency_key=f"email:po:{po_number}",
        )

        thread.state = ThreadState.AWARDED.value
        audit.record(
            session,
            action="po.issued",
            summary=(
                f"Issued {po_number} to {thread.supplier.code}: "
                f"{allocation.quantity_tonnes:g}t at {order.currency} "
                f"{allocation.price_per_tonne:,.2f}/t "
                f"(total {order.currency} {allocation.total_value:,.2f})"
            ),
            procurement_id=procurement.id,
            thread_id=thread.id,
            actor="agent",
            detail={
                "po_number": po_number,
                "award_round": award_round,
                "split": plan.is_split,
                "notes": plan.notes,
            },
        )

    if not plan.is_fully_covered:
        audit.record(
            session,
            action="award.shortfall",
            summary=(
                f"Awarded {plan.covered_quantity:g}t of {procurement.quantity_tonnes:g}t; "
                f"{plan.shortfall:g}t remains unsourced"
            ),
            procurement_id=procurement.id,
            actor="engine",
            detail={"shortfall_tonnes": plan.shortfall, "notes": plan.notes},
        )

    _set_state(session, procurement, ProcurementState.PO_SENT)

    enqueue(
        session,
        kind=TaskKind.PO_DEADLINE,
        payload={"award_round": award_round, "thread_ids": awarded_thread_ids},
        procurement_id=procurement.id,
        delay_seconds=engine.settings.po_confirmation_deadline_seconds,
        idempotency_key=f"po-deadline:{procurement.id}:{award_round}",
    )
    enqueue(
        session,
        kind=TaskKind.NOTIFY_UNSUCCESSFUL,
        payload={"awarded_thread_ids": awarded_thread_ids},
        procurement_id=procurement.id,
        idempotency_key=f"regrets:{procurement.id}:{award_round}",
    )


@register(TaskKind.PO_DEADLINE)
def handle_po_deadline(ctx: TaskContext) -> None:
    """A supplier that never confirms is treated as a rejection and re-awarded."""
    session = ctx.session
    procurement = session.get(Procurement, ctx.procurement_id)
    if procurement is None or procurement.procurement_state.is_terminal:
        return

    award_round = int(ctx.payload.get("award_round", 0))
    stale: list[int] = []

    for order in procurement.purchase_orders:
        if order.status != "issued":
            continue
        stale.append(order.thread_id)
        order.status = "rejected"
        order.rejection_reason = "No confirmation received before the deadline"
        thread = session.get(SupplierThread, order.thread_id)
        if thread is not None:
            thread.state = ThreadState.PO_REJECTED.value

    if not stale:
        return

    audit.record(
        session,
        action="po.confirmation_timeout",
        summary=f"{len(stale)} purchase order(s) were not confirmed in time",
        procurement_id=procurement.id,
        actor="engine",
        detail={"thread_ids": stale, "award_round": award_round},
    )

    _reaward(ctx, procurement, exclude_thread_ids=stale, reason="confirmation_timeout")


def _reaward(ctx: TaskContext, procurement: Procurement, exclude_thread_ids: list[int], reason: str) -> None:
    """Re-run the award, skipping suppliers that fell through."""
    session = ctx.session

    previously_excluded: set[int] = set()
    for order in procurement.purchase_orders:
        if order.status == "rejected":
            previously_excluded.add(order.thread_id)
    excluded = sorted(previously_excluded | set(exclude_thread_ids))

    next_round = max(
        (int(po.po_number.split("-R")[1].split("-")[0]) for po in procurement.purchase_orders),
        default=0,
    ) + 1

    remaining = [t for t, _ in _live_quotes(procurement) if t.id not in excluded]
    if not remaining:
        _set_state(session, procurement, ProcurementState.FAILED, reason)
        procurement.failure_reason = (
            "Every shortlisted supplier either declined, went silent, or did not confirm "
            "the purchase order. Escalated to the production manager."
        )
        audit.record(
            session,
            action="award.exhausted",
            summary="No supplier left to award; escalating to a human",
            procurement_id=procurement.id,
            actor="engine",
            detail={"excluded_thread_ids": excluded, "reason": reason},
        )
        return

    # Re-open the award path (PO_SENT/AWARDED short-circuits it otherwise).
    _set_state(session, procurement, ProcurementState.EVALUATING, f"re-award after {reason}")

    enqueue(
        session,
        kind=TaskKind.AWARD_AND_SEND_PO,
        payload={"award_round": next_round, "exclude_thread_ids": excluded},
        procurement_id=procurement.id,
        idempotency_key=f"award:{procurement.id}:{next_round}",
    )


@register(TaskKind.NOTIFY_UNSUCCESSFUL)
def handle_notify_unsuccessful(ctx: TaskContext) -> None:
    """Courtesy regret emails — also stops suppliers chasing us for a decision."""
    session = ctx.session
    engine = ctx.engine
    procurement = session.get(Procurement, ctx.procurement_id)
    if procurement is None:
        return

    awarded = set(ctx.payload.get("awarded_thread_ids") or [])

    for thread in procurement.threads:
        if thread.id in awarded:
            continue
        if thread.thread_state not in (ThreadState.QUOTED, ThreadState.NEGOTIATING):
            continue

        draft = engine.composer.regret(
            supplier_name=thread.supplier.contact_name or thread.supplier.name,
            reference=procurement.reference,
        )
        send_threaded_email(
            session=session,
            transport=engine.transport,
            settings=engine.settings,
            thread_id=thread.id,
            draft=draft,
            purpose="regret",
            idempotency_key=f"email:regret:{thread.id}",
        )
        thread.state = ThreadState.NOT_SELECTED.value


def _finalise_if_all_confirmed(ctx: TaskContext, procurement: Procurement) -> None:
    """Complete the procurement once every issued PO has been confirmed."""
    session = ctx.session
    live_orders = [po for po in procurement.purchase_orders if po.status != "rejected"]
    if not live_orders:
        return
    if any(order.status != "confirmed" for order in live_orders):
        return

    total = sum(order.total_value for order in live_orders)
    quantity = sum(order.quantity_tonnes for order in live_orders)

    _set_state(session, procurement, ProcurementState.COMPLETED)
    audit.record(
        session,
        action="procurement.completed",
        summary=(
            f"{procurement.reference} complete: {quantity:g}t secured for "
            f"{procurement.currency} {total:,.2f} across "
            f"{len(live_orders)} purchase order(s)"
        ),
        procurement_id=procurement.id,
        actor="engine",
        detail={
            "purchase_orders": [
                {
                    "po_number": order.po_number,
                    "supplier": order.thread.supplier.code,
                    "quantity_tonnes": order.quantity_tonnes,
                    "price_per_tonne": order.price_per_tonne,
                    "total_value": order.total_value,
                }
                for order in live_orders
            ],
            "total_value": total,
        },
    )
