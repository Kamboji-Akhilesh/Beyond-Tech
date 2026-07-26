"""Workflow engine behaviour: idempotency, retries, crash recovery, resume.

The engine's worker threads are deliberately not started. Tests drive
`run_due_tasks()` by hand so assertions are deterministic rather than racing a
background loop.
"""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import select

from app.db.models import (
    EmailMessage,
    Procurement,
    SupplierThread,
    WorkflowTask,
    utcnow,
)
from app.domain.enums import ProcurementState, TaskKind, TaskStatus
from app.services import procurement as procurement_service
from app.workflow.engine import PermanentTaskError, enqueue, register


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def create_request(session_factory, **overrides) -> str:
    with session_factory() as session:
        procurement = procurement_service.create_procurement(
            session,
            grade=overrides.pop("grade", "Shankar-6"),
            quantity_tonnes=overrides.pop("quantity_tonnes", 100.0),
            target_price_per_tonne=overrides.pop("target_price_per_tonne", 1800.0),
            delivery_location="Coimbatore, India",
            **overrides,
        )
        session.commit()
        return procurement.reference


def load(session_factory, reference: str) -> Procurement:
    """Detached snapshot — scalar columns only, relationships will not lazy-load."""
    with session_factory() as session:
        return session.execute(
            select(Procurement).where(Procurement.reference == reference)
        ).scalar_one()


def detail(session_factory, reference: str) -> dict:
    """Full nested view, built while the session is still open."""
    with session_factory() as session:
        procurement = session.execute(
            select(Procurement).where(Procurement.reference == reference)
        ).scalar_one()
        return procurement_service.procurement_detail(session, procurement)


def force_due(session_factory, kind: TaskKind) -> int:
    """Pull any scheduled task of `kind` forward so it runs on the next tick."""
    with session_factory() as session:
        tasks = list(
            session.execute(
                select(WorkflowTask).where(
                    WorkflowTask.kind == kind.value,
                    WorkflowTask.status == TaskStatus.PENDING.value,
                )
            ).scalars()
        )
        for task in tasks:
            task.run_at = utcnow() - dt.timedelta(seconds=1)
        session.commit()
        return len(tasks)


def pump(engine, simulator=None, rounds: int = 40) -> None:
    """Alternate the worker, the inbox poller and the supplier simulator."""
    from app.workflow.tasks import ingest_inbound_email

    for _ in range(rounds):
        worked = engine.run_due_tasks(limit=50)

        if simulator is not None:
            worked += simulator.run_once()

        for message in engine.inbox.fetch_new():
            ingest_inbound_email(engine, message)
            engine.inbox.mark_consumed(message)
            worked += 1

        if not worked:
            break


@pytest.fixture()
def simulator(settings):
    from scripts.simulate_supplier_replies import SupplierSimulator

    return SupplierSimulator(settings.mailbox_path, seed=11)


# ---------------------------------------------------------------------------
# idempotency
# ---------------------------------------------------------------------------


class TestIdempotency:
    def test_enqueueing_the_same_key_twice_creates_one_task(self, session_factory):
        with session_factory() as session:
            first = enqueue(session, kind=TaskKind.MATCH_SUPPLIERS, idempotency_key="dup")
            session.commit()
            second = enqueue(session, kind=TaskKind.MATCH_SUPPLIERS, idempotency_key="dup")
            session.commit()

            assert first is not None
            assert second is None
            count = len(
                list(
                    session.execute(
                        select(WorkflowTask).where(WorkflowTask.idempotency_key == "dup")
                    ).scalars()
                )
            )
            assert count == 1

    def test_sending_the_same_email_twice_delivers_once(
        self, engine, session_factory, seeded_suppliers
    ):
        from app.agents.composer import Draft
        from app.services.mailer import send_threaded_email

        reference = create_request(session_factory)
        engine.run_due_tasks()  # match suppliers

        with session_factory() as session:
            thread = session.execute(select(SupplierThread)).scalars().first()
            thread_id = thread.id

        draft = Draft(subject="Test message", body="Body of the test message.")
        kwargs = dict(
            transport=engine.transport,
            settings=engine.settings,
            thread_id=thread_id,
            draft=draft,
            purpose="test",
            idempotency_key="email:test:1",
        )

        with session_factory() as session:
            first = send_threaded_email(session=session, **kwargs)
        with session_factory() as session:
            second = send_threaded_email(session=session, **kwargs)

        assert not first.was_duplicate
        assert second.was_duplicate
        assert first.message_id == second.message_id

        with session_factory() as session:
            rows = list(
                session.execute(
                    select(EmailMessage).where(EmailMessage.idempotency_key == "email:test:1")
                ).scalars()
            )
        assert len(rows) == 1

    def test_unconfirmed_reservation_is_resent_with_the_same_message_id(
        self, engine, session_factory, seeded_suppliers
    ):
        """Simulates a crash between reserving and confirming a send."""
        from app.agents.composer import Draft
        from app.services.mailer import send_threaded_email

        create_request(session_factory)
        engine.run_due_tasks()

        with session_factory() as session:
            thread_id = session.execute(select(SupplierThread)).scalars().first().id

        kwargs = dict(
            transport=engine.transport,
            settings=engine.settings,
            thread_id=thread_id,
            draft=Draft(subject="Crash test", body="Body."),
            purpose="test",
            idempotency_key="email:crash:1",
        )

        with session_factory() as session:
            first = send_threaded_email(session=session, **kwargs)
            # Roll the confirmation back, as a crash would.
            row = session.execute(
                select(EmailMessage).where(EmailMessage.idempotency_key == "email:crash:1")
            ).scalar_one()
            row.processed = False
            session.commit()

        with session_factory() as session:
            retry = send_threaded_email(session=session, **kwargs)

        # Same Message-ID means the recipient's mail server can dedupe it.
        assert retry.message_id == first.message_id
        assert not retry.was_duplicate

    def test_duplicate_inbound_delivery_is_ignored(
        self, engine, session_factory, seeded_suppliers
    ):
        from app.workflow.tasks import ingest_inbound_email

        create_request(session_factory)
        engine.run_due_tasks()  # match
        engine.run_due_tasks()  # send RFQs

        with session_factory() as session:
            thread = session.execute(select(SupplierThread)).scalars().first()
            token, thread_id = thread.thread_token, thread.id

        from app.mail.models import InboundEmail

        message = InboundEmail(
            message_id="<duplicate-me@supplier.example>",
            from_address="sales@gujaratcotton.example",
            to_address=engine.settings.buyer_email,
            subject=f"Re: [ACME-RFQ-{token}] quotation",
            body="Price USD 1,800.00 per tonne for 100 MT, 21 days, Net 30.",
        )

        ingest_inbound_email(engine, message)
        ingest_inbound_email(engine, message)  # mail server retry

        with session_factory() as session:
            rows = list(
                session.execute(
                    select(EmailMessage).where(
                        EmailMessage.rfc_message_id == "<duplicate-me@supplier.example>"
                    )
                ).scalars()
            )
            tasks = list(
                session.execute(
                    select(WorkflowTask).where(WorkflowTask.kind == TaskKind.PROCESS_INBOUND.value)
                ).scalars()
            )

        assert len(rows) == 1, "the duplicate must not create a second email row"
        assert len(tasks) == 1, "the duplicate must not queue a second processing task"


# ---------------------------------------------------------------------------
# retries, failures and crash recovery
# ---------------------------------------------------------------------------


class TestFailureHandling:
    def test_transient_failure_is_retried_with_backoff(self, engine, session_factory):
        calls = {"n": 0}

        @register(TaskKind.NOTIFY_UNSUCCESSFUL)
        def flaky(ctx):
            calls["n"] += 1
            raise RuntimeError("transient upstream failure")

        with session_factory() as session:
            enqueue(session, kind=TaskKind.NOTIFY_UNSUCCESSFUL, max_attempts=3)
            session.commit()

        engine.run_due_tasks()
        assert calls["n"] == 1

        with session_factory() as session:
            task = session.execute(select(WorkflowTask)).scalars().one()
            assert task.status == TaskStatus.PENDING.value
            assert task.attempts == 1
            assert task.run_at > utcnow(), "retry must be scheduled into the future"
            assert "transient upstream failure" in task.last_error

    def test_task_dies_after_max_attempts(self, engine, session_factory):
        @register(TaskKind.NOTIFY_UNSUCCESSFUL)
        def always_fails(ctx):
            raise RuntimeError("permanent upstream failure")

        with session_factory() as session:
            enqueue(session, kind=TaskKind.NOTIFY_UNSUCCESSFUL, max_attempts=2)
            session.commit()

        for _ in range(2):
            force_due(session_factory, TaskKind.NOTIFY_UNSUCCESSFUL)
            engine.run_due_tasks()

        with session_factory() as session:
            task = session.execute(select(WorkflowTask)).scalars().one()
            assert task.status == TaskStatus.DEAD.value
            assert task.attempts == 2

    def test_permanent_error_skips_the_retry_budget(self, engine, session_factory):
        @register(TaskKind.NOTIFY_UNSUCCESSFUL)
        def unrecoverable(ctx):
            raise PermanentTaskError("the referenced record was deleted")

        with session_factory() as session:
            enqueue(session, kind=TaskKind.NOTIFY_UNSUCCESSFUL, max_attempts=5)
            session.commit()

        engine.run_due_tasks()

        with session_factory() as session:
            task = session.execute(select(WorkflowTask)).scalars().one()
            assert task.status == TaskStatus.DEAD.value
            assert task.attempts == 1, "a permanent error must not burn five attempts"

    def test_expired_lease_is_reclaimed_after_a_crash(self, engine, session_factory):
        """A worker that dies mid-task leaves the row RUNNING; the lease expiring
        is what lets another worker pick it up. No special recovery code runs."""
        calls = {"n": 0}

        @register(TaskKind.NOTIFY_UNSUCCESSFUL)
        def counts(ctx):
            calls["n"] += 1

        with session_factory() as session:
            task = enqueue(session, kind=TaskKind.NOTIFY_UNSUCCESSFUL)
            session.commit()
            task_id = task.id

        # Simulate the crash: claimed, leased, then the process vanished.
        with session_factory() as session:
            crashed = session.get(WorkflowTask, task_id)
            crashed.status = TaskStatus.RUNNING.value
            crashed.lease_owner = "dead-worker:9999"
            crashed.lease_expires_at = utcnow() + dt.timedelta(seconds=60)
            session.commit()

        assert engine.run_due_tasks() == 0, "a live lease must not be stolen"
        assert calls["n"] == 0

        with session_factory() as session:
            crashed = session.get(WorkflowTask, task_id)
            crashed.lease_expires_at = utcnow() - dt.timedelta(seconds=1)
            session.commit()

        assert engine.run_due_tasks() == 1, "an expired lease must be reclaimed"
        assert calls["n"] == 1

        with session_factory() as session:
            assert session.get(WorkflowTask, task_id).status == TaskStatus.DONE.value


# ---------------------------------------------------------------------------
# end-to-end
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_full_procurement_reaches_a_confirmed_purchase_order(
        self, engine, session_factory, simulator, seeded_suppliers
    ):
        reference = create_request(session_factory)

        pump(engine, simulator)                       # RFQs out, quotes back in
        force_due(session_factory, TaskKind.RFQ_DEADLINE)
        pump(engine, simulator)                       # evaluate -> negotiate
        force_due(session_factory, TaskKind.RFQ_DEADLINE)
        pump(engine, simulator)                       # award, PO, confirmation

        assert load(session_factory, reference).state == ProcurementState.COMPLETED.value

        view = detail(session_factory, reference)
        assert view["purchase_orders"], "a purchase order must have been issued"
        assert all(po["status"] == "confirmed" for po in view["purchase_orders"])
        assert view["totals"]["quantity_awarded"] == pytest.approx(100.0)

    def test_edge_cases_are_all_exercised(
        self, engine, session_factory, simulator, seeded_suppliers
    ):
        reference = create_request(session_factory)

        pump(engine, simulator)
        force_due(session_factory, TaskKind.RFQ_DEADLINE)
        pump(engine, simulator)
        force_due(session_factory, TaskKind.RFQ_DEADLINE)
        pump(engine, simulator)

        with session_factory() as session:
            procurement = session.execute(
                select(Procurement).where(Procurement.reference == reference)
            ).scalar_one()
            states = {t.supplier.code: t.state for t in procurement.threads}
            events = {e["action"] for e in procurement_service.audit_timeline(session, procurement.id)}

            partial = [
                q
                for t in procurement.threads
                for q in t.quotes
                if q.quantity_tonnes and q.quantity_tonnes < procurement.quantity_tonnes
            ]
            pdf_emails = [
                m
                for m in session.execute(select(EmailMessage)).scalars()
                if any(a.get("content_type") == "application/pdf" for a in m.attachments)
            ]

        assert states.get("SUP-008") == "declined", "explicit decline"
        assert states.get("SUP-005") == "no_response", "silent supplier times out"
        assert partial, "partial-quantity quote recorded"
        assert pdf_emails, "PDF quotation received"
        assert any(a.get("extracted_text") for m in pdf_emails for a in m.attachments), (
            "PDF text extracted"
        )
        assert "clarification.answered" in events, "supplier question answered"
        assert "negotiation.sent" in events, "negotiation round ran"
        assert "po.issued" in events and "po.confirmed" in events

    def test_workflow_resumes_after_a_restart(
        self, settings, session_factory, simulator, seeded_suppliers
    ):
        """Kill the engine mid-flight, build a brand new one, and finish the job.

        Nothing is carried in memory between the two engines - the second one
        rebuilds entirely from the database.
        """
        from app.agents.llm import LLMGateway
        from app.workflow.engine import WorkflowEngine

        reference = create_request(session_factory)

        first = WorkflowEngine(
            settings=settings, session_factory=session_factory, gateway=LLMGateway(settings)
        )
        first.run_due_tasks()   # match suppliers
        first.run_due_tasks()   # dispatch some RFQs

        mid_state = load(session_factory, reference).state
        assert mid_state not in (
            ProcurementState.COMPLETED.value,
            ProcurementState.FAILED.value,
        ), "the test needs to interrupt genuinely mid-flight"

        del first  # process dies here

        second = WorkflowEngine(
            settings=settings, session_factory=session_factory, gateway=LLMGateway(settings)
        )
        pump(second, simulator)
        force_due(session_factory, TaskKind.RFQ_DEADLINE)
        pump(second, simulator)
        force_due(session_factory, TaskKind.RFQ_DEADLINE)
        pump(second, simulator)

        assert load(session_factory, reference).state == ProcurementState.COMPLETED.value

    def test_no_quotes_fails_cleanly_rather_than_hanging(
        self, engine, session_factory, seeded_suppliers
    ):
        reference = create_request(session_factory)

        pump(engine, simulator=None)  # RFQs go out, nobody ever replies
        force_due(session_factory, TaskKind.RFQ_DEADLINE)
        pump(engine, simulator=None)

        procurement = load(session_factory, reference)
        assert procurement.state == ProcurementState.FAILED.value
        assert "usable quotation" in procurement.failure_reason


class TestUnmatchedMail:
    def test_email_from_a_stranger_is_parked_not_guessed(
        self, engine, session_factory, seeded_suppliers
    ):
        from app.mail.models import InboundEmail
        from app.workflow.tasks import ingest_inbound_email

        create_request(session_factory)
        engine.run_due_tasks()
        engine.run_due_tasks()

        ingest_inbound_email(
            engine,
            InboundEmail(
                message_id="<stranger@nowhere.example>",
                from_address="someone@totally-unknown.example",
                to_address=engine.settings.buyer_email,
                subject="Hello",
                body="We sell cotton, are you buying?",
            ),
        )

        with session_factory() as session:
            row = session.execute(
                select(EmailMessage).where(
                    EmailMessage.rfc_message_id == "<stranger@nowhere.example>"
                )
            ).scalar_one()
            assert row.thread_id is None, "must not be attached to a guessed thread"
            assert "Unmatched" in row.processing_error

            stats = procurement_service.system_stats(session)
            assert stats["unmatched_emails"] == 1
