"""Idempotent outbound email.

Sending is the one irreversible side effect in this system, so it uses a
reserve-then-send protocol rather than a naive "send, then log":

  1. **Reserve** — insert an `email_messages` row carrying the caller's
     `idempotency_key` and a *pre-generated* Message-ID, then **commit**. The
     unique index on `idempotency_key` means a concurrent or retried attempt
     loses the race and sees the existing reservation.
  2. **Send** — hand the reserved Message-ID to the transport, with no database
     transaction open.
  3. **Confirm** — mark the row `processed`.

Crash windows and how they resolve:

  * dies after (1)  -> retry finds an unconfirmed reservation and re-sends with
    the *same* Message-ID, so the recipient's MTA (and our mock mailbox) can
    dedupe it.
  * dies after (2)  -> same as above: at-least-once delivery with a stable
    Message-ID, which is the strongest guarantee SMTP allows.
  * dies after (3)  -> retry sees `processed=True` and does nothing.

The caller's session is used throughout, and committed at step 1. Opening a
second connection here would deadlock against the caller's own write lock on
SQLite, and would make the reservation invisible to the caller's transaction on
any engine.
"""

from __future__ import annotations

import logging
from email.utils import make_msgid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.agents.composer import Draft
from app.db.models import EmailMessage, SupplierThread
from app.domain.enums import MessageDirection
from app.mail.models import OutboundEmail
from app.mail.threading import format_subject
from app.mail.transport import EmailTransport
from app.services import audit
from app.settings import Settings

logger = logging.getLogger(__name__)


class SendResult:
    __slots__ = ("message_id", "email_row_id", "was_duplicate")

    def __init__(self, message_id: str, email_row_id: int, was_duplicate: bool) -> None:
        self.message_id = message_id
        self.email_row_id = email_row_id
        self.was_duplicate = was_duplicate


def send_threaded_email(
    *,
    session: Session,
    transport: EmailTransport,
    settings: Settings,
    thread_id: int,
    draft: Draft,
    purpose: str,
    idempotency_key: str,
) -> SendResult:
    """Send `draft` on a supplier thread exactly once per `idempotency_key`."""
    existing = session.execute(
        select(EmailMessage).where(EmailMessage.idempotency_key == idempotency_key)
    ).scalar_one_or_none()

    if existing is not None and existing.processed:
        logger.info(
            "Send skipped, already delivered (key=%s, msg=%s)",
            idempotency_key,
            existing.rfc_message_id,
        )
        return SendResult(existing.rfc_message_id, existing.id, was_duplicate=True)

    thread = session.get(SupplierThread, thread_id)
    if thread is None:
        raise ValueError(f"SupplierThread {thread_id} not found")

    # --- step 1: reserve ---------------------------------------------------
    if existing is not None:
        # A previous attempt reserved but never confirmed. Re-send the identical
        # message rather than minting a new one.
        reservation = existing
        logger.warning(
            "Re-sending unconfirmed reservation %s with its original Message-ID %s",
            idempotency_key,
            existing.rfc_message_id,
        )
    else:
        reservation = EmailMessage(
            thread_id=thread.id,
            procurement_id=thread.procurement_id,
            direction=MessageDirection.OUTBOUND.value,
            rfc_message_id=make_msgid(domain="acme-textiles.example"),
            in_reply_to=thread.last_outbound_message_id,
            from_address=settings.buyer_email,
            to_address=thread.supplier.contact_email,
            subject=format_subject(thread.thread_token, draft.subject),
            body=draft.body,
            idempotency_key=idempotency_key,
            purpose=purpose,
            processed=False,
        )
        session.add(reservation)
        try:
            # Commit so the reservation is durable before the irreversible send,
            # and so no write lock is held while we talk to the mail server.
            session.commit()
        except IntegrityError:
            session.rollback()
            winner = session.execute(
                select(EmailMessage).where(EmailMessage.idempotency_key == idempotency_key)
            ).scalar_one()
            logger.info("Lost the reservation race for %s; skipping send", idempotency_key)
            return SendResult(winner.rfc_message_id, winner.id, was_duplicate=True)

    # --- step 2: send ------------------------------------------------------
    outbound = OutboundEmail(
        to_address=reservation.to_address,
        subject=reservation.subject,
        body=reservation.body,
        from_address=settings.buyer_email,
        from_name=settings.buyer_name,
        in_reply_to=reservation.in_reply_to,
        references=[reservation.in_reply_to] if reservation.in_reply_to else [],
        message_id=reservation.rfc_message_id,
    )
    transport.send(outbound)

    # --- step 3: confirm ---------------------------------------------------
    reservation.processed = True
    thread.last_outbound_message_id = reservation.rfc_message_id
    audit.record(
        session,
        action="email.sent",
        summary=f"Sent '{purpose}' to {reservation.to_address}",
        procurement_id=thread.procurement_id,
        thread_id=thread.id,
        actor="agent",
        detail={
            "purpose": purpose,
            "subject": reservation.subject,
            "message_id": reservation.rfc_message_id,
            "idempotency_key": idempotency_key,
        },
    )
    session.commit()

    return SendResult(reservation.rfc_message_id, reservation.id, was_duplicate=False)
