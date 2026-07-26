"""Durable workflow engine.

A procurement runs for days: RFQs go out, suppliers reply whenever they reply,
deadlines fire, a purchase order is issued and confirmed. None of that can live
in memory, so the whole thing is modelled as a persisted task queue.

Design points that make it survive restarts and partial failures:

* **Every step is a row.** `workflow_tasks` holds the kind, payload, scheduled
  time, attempt count and last error. Nothing is scheduled with `sleep()`.
* **Leased claims.** A worker claims a task with a compare-and-swap update and
  holds a time-boxed lease. If the process dies mid-step, the lease expires and
  another worker (or the same one after restart) re-claims it — this is the
  crash-recovery mechanism, and it needs no special startup code.
* **Idempotent scheduling.** `idempotency_key` is unique, so enqueueing the same
  logical step twice is a no-op rather than a duplicate email.
* **Bounded retries with backoff.** After `max_attempts` a task is marked `dead`
  and audited for human attention; it never spins forever.
* **Handlers are re-runnable.** Because delivery is at-least-once, every handler
  is written so that running it twice has the same effect as running it once.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import random
import socket
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.agents.composer import EmailComposer
from app.agents.extractor import QuoteExtractor
from app.agents.identity import IdentityResolver
from app.agents.llm import LLMGateway, get_gateway
from app.agents.negotiator import Negotiator
from app.db.base import get_session_factory
from app.db.models import WorkflowTask, utcnow
from app.domain.enums import TaskKind, TaskStatus
from app.mail.inbox import EmailInbox, build_inbox
from app.mail.transport import EmailTransport, build_transport
from app.services import audit
from app.settings import Settings, get_settings

logger = logging.getLogger(__name__)

BACKOFF_BASE_SECONDS = 5
BACKOFF_MAX_SECONDS = 300
CLAIM_BATCH_SIZE = 10


@dataclass(slots=True)
class TaskContext:
    """Everything a handler needs. The session is committed by the engine."""

    session: Session
    task: WorkflowTask
    engine: "WorkflowEngine"

    @property
    def payload(self) -> dict[str, Any]:
        return self.task.payload

    @property
    def procurement_id(self) -> int | None:
        return self.task.procurement_id


Handler = Callable[[TaskContext], None]
HANDLERS: dict[str, Handler] = {}


def register(kind: TaskKind) -> Callable[[Handler], Handler]:
    """Decorator used by `app.workflow.tasks` to bind a handler to a task kind."""

    def decorator(func: Handler) -> Handler:
        HANDLERS[kind.value] = func
        return func

    return decorator


class PermanentTaskError(RuntimeError):
    """A failure retrying cannot fix — fail the task immediately."""


def enqueue(
    session: Session,
    *,
    kind: TaskKind,
    payload: dict[str, Any] | None = None,
    procurement_id: int | None = None,
    delay_seconds: float = 0.0,
    run_at: dt.datetime | None = None,
    idempotency_key: str | None = None,
    max_attempts: int = 5,
) -> WorkflowTask | None:
    """Schedule a step. Returns None when `idempotency_key` was already used.

    Joins the caller's transaction, so a step is only scheduled if the state
    change that motivated it also commits.
    """
    if idempotency_key:
        existing = session.execute(
            select(WorkflowTask).where(WorkflowTask.idempotency_key == idempotency_key)
        ).scalar_one_or_none()
        if existing is not None:
            logger.debug("Task %s already scheduled (key=%s)", kind.value, idempotency_key)
            return None

    scheduled_for = run_at or (utcnow() + dt.timedelta(seconds=delay_seconds))
    task = WorkflowTask(
        procurement_id=procurement_id,
        kind=kind.value,
        run_at=scheduled_for,
        status=TaskStatus.PENDING.value,
        max_attempts=max_attempts,
        idempotency_key=idempotency_key,
    )
    task.payload = payload or {}
    session.add(task)

    try:
        session.flush()
    except IntegrityError:
        # Concurrent enqueue of the same key.
        session.rollback()
        logger.debug("Concurrent enqueue lost the race for key=%s", idempotency_key)
        return None

    logger.debug("Enqueued %s (id=%s) for %s", kind.value, task.id, scheduled_for)
    return task


class WorkflowEngine:
    """Owns the worker threads, the mail adapters and the agent instances."""

    def __init__(
        self,
        settings: Settings | None = None,
        session_factory: sessionmaker[Session] | None = None,
        transport: EmailTransport | None = None,
        inbox: EmailInbox | None = None,
        gateway: LLMGateway | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.session_factory = session_factory or get_session_factory()
        self.transport = transport or build_transport(self.settings)
        self.inbox = inbox or build_inbox(self.settings)
        self.gateway = gateway or get_gateway(self.settings)

        self.composer = EmailComposer(self.gateway, self.settings.buyer_name)
        self.extractor = QuoteExtractor(self.gateway)
        self.negotiator = Negotiator(self.gateway)
        self.identity = IdentityResolver(self.gateway)

        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{threading.get_ident()}"

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

        # Import for the side effect of registering handlers.
        from app.workflow import tasks  # noqa: F401

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Start the task worker and the inbox poller as daemon threads."""
        if self._threads:
            return
        self._stop.clear()

        self._threads = [
            threading.Thread(target=self._worker_loop, name="workflow-worker", daemon=True),
            threading.Thread(target=self._inbox_loop, name="inbox-poller", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

        logger.info(
            "Workflow engine started (worker=%s, email_mode=%s, llm=%s)",
            self.worker_id,
            self.settings.email_mode,
            "gemini" if self.gateway.available else "rule-based fallback",
        )

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=timeout)
        self._threads.clear()
        self.transport.close()
        self.inbox.close()
        logger.info("Workflow engine stopped")

    # -- loops --------------------------------------------------------------

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                processed = self.run_due_tasks()
            except Exception:  # a loop crash would silently halt the workflow
                logger.exception("Worker loop error")
                processed = 0
            # Only idle when there was nothing to do, so bursts drain quickly.
            self._stop.wait(0.05 if processed else self.settings.worker_poll_seconds)

    def _inbox_loop(self) -> None:
        from app.workflow.tasks import ingest_inbound_email

        while not self._stop.is_set():
            try:
                messages = self.inbox.fetch_new()
                for message in messages:
                    try:
                        ingest_inbound_email(self, message)
                    except Exception:
                        logger.exception("Failed to ingest %s", message.message_id)
                    else:
                        self.inbox.mark_consumed(message)
            except Exception as exc:
                logger.warning("Inbox poll failed (will retry): %s", exc)
            self._stop.wait(self.settings.inbox_poll_seconds)

    # -- task execution -----------------------------------------------------

    def run_due_tasks(self, limit: int = CLAIM_BATCH_SIZE) -> int:
        """Claim and run up to `limit` due tasks. Returns how many ran."""
        processed = 0
        for task_id in self._claimable_task_ids(limit):
            if self._stop.is_set():
                break
            if self._claim(task_id):
                self._execute(task_id)
                processed += 1
        return processed

    def _claimable_task_ids(self, limit: int) -> list[int]:
        now = utcnow()
        with self.session_factory() as session:
            stmt = (
                select(WorkflowTask.id)
                .where(
                    or_(
                        # Due and waiting.
                        (WorkflowTask.status == TaskStatus.PENDING.value)
                        & (WorkflowTask.run_at <= now),
                        # Orphaned by a crashed worker — lease expired.
                        (WorkflowTask.status == TaskStatus.RUNNING.value)
                        & (WorkflowTask.lease_expires_at < now),
                    )
                )
                .order_by(WorkflowTask.run_at.asc(), WorkflowTask.id.asc())
                .limit(limit)
            )
            return list(session.execute(stmt).scalars())

    def _claim(self, task_id: int) -> bool:
        """Compare-and-swap the task into RUNNING under a fresh lease."""
        now = utcnow()
        expires = now + dt.timedelta(seconds=self.settings.task_lease_seconds)

        with self.session_factory() as session:
            result = session.execute(
                update(WorkflowTask)
                .where(
                    WorkflowTask.id == task_id,
                    or_(
                        (WorkflowTask.status == TaskStatus.PENDING.value)
                        & (WorkflowTask.run_at <= now),
                        (WorkflowTask.status == TaskStatus.RUNNING.value)
                        & (WorkflowTask.lease_expires_at < now),
                    ),
                )
                .values(
                    status=TaskStatus.RUNNING.value,
                    lease_owner=self.worker_id,
                    lease_expires_at=expires,
                    updated_at=now,
                )
            )
            session.commit()
            claimed = result.rowcount == 1

        if not claimed:
            logger.debug("Task %s was claimed by another worker", task_id)
        return claimed

    def _execute(self, task_id: int) -> None:
        with self.session_factory() as session:
            task = session.get(WorkflowTask, task_id)
            if task is None:  # pragma: no cover - deleted mid-flight
                return

            task.attempts += 1
            # Commit the counter immediately: it must survive a crash inside the
            # handler, and holding a write lock across a handler (which sends
            # mail and may call the model) would serialise the whole engine.
            session.commit()

            handler = HANDLERS.get(task.kind)

            if handler is None:
                task.status = TaskStatus.DEAD.value
                task.last_error = f"No handler registered for '{task.kind}'"
                logger.error("No handler for task kind %s (id=%s)", task.kind, task.id)
                session.commit()
                return

            logger.info(
                "Running %s (id=%s, attempt %d/%d, proc=%s)",
                task.kind,
                task.id,
                task.attempts,
                task.max_attempts,
                task.procurement_id,
            )

            try:
                handler(TaskContext(session=session, task=task, engine=self))
            except PermanentTaskError as exc:
                session.rollback()
                self._mark_dead(task_id, str(exc), permanent=True)
            except Exception as exc:
                session.rollback()
                self._handle_failure(task_id, exc)
            else:
                task.status = TaskStatus.DONE.value
                task.lease_owner = None
                task.lease_expires_at = None
                task.last_error = None
                session.commit()

    def _handle_failure(self, task_id: int, exc: Exception) -> None:
        detail = f"{type(exc).__name__}: {exc}"
        logger.warning("Task %s failed: %s", task_id, detail)
        logger.debug("%s", traceback.format_exc())

        with self.session_factory() as session:
            task = session.get(WorkflowTask, task_id)
            if task is None:  # pragma: no cover
                return

            if task.attempts >= task.max_attempts:
                task.status = TaskStatus.DEAD.value
                task.last_error = detail
                task.lease_owner = None
                task.lease_expires_at = None
                audit.record(
                    session,
                    action="task.dead",
                    summary=f"Task {task.kind} gave up after {task.attempts} attempts",
                    procurement_id=task.procurement_id,
                    actor="engine",
                    detail={"task_id": task.id, "error": detail, "payload": task.payload},
                )
                logger.error(
                    "Task %s (%s) is DEAD after %d attempts: %s",
                    task.id,
                    task.kind,
                    task.attempts,
                    detail,
                )
            else:
                delay = min(
                    BACKOFF_MAX_SECONDS, BACKOFF_BASE_SECONDS * (2 ** (task.attempts - 1))
                ) + random.uniform(0, 2)
                task.status = TaskStatus.PENDING.value
                task.run_at = utcnow() + dt.timedelta(seconds=delay)
                task.last_error = detail
                task.lease_owner = None
                task.lease_expires_at = None
                logger.info(
                    "Task %s will retry in %.1fs (attempt %d/%d)",
                    task.id,
                    delay,
                    task.attempts,
                    task.max_attempts,
                )

            session.commit()

    def _mark_dead(self, task_id: int, reason: str, permanent: bool = False) -> None:
        with self.session_factory() as session:
            task = session.get(WorkflowTask, task_id)
            if task is None:  # pragma: no cover
                return
            task.status = TaskStatus.DEAD.value
            task.last_error = reason
            task.lease_owner = None
            task.lease_expires_at = None
            audit.record(
                session,
                action="task.dead",
                summary=(
                    f"Task {task.kind} failed permanently: {reason}"
                    if permanent
                    else f"Task {task.kind} is dead: {reason}"
                ),
                procurement_id=task.procurement_id,
                actor="engine",
                detail={"task_id": task.id, "payload": task.payload},
            )
            session.commit()
        logger.error("Task %s marked dead: %s", task_id, reason)


_engine: WorkflowEngine | None = None


def get_engine_instance() -> WorkflowEngine:
    global _engine
    if _engine is None:
        _engine = WorkflowEngine()
    return _engine


def set_engine_instance(engine: WorkflowEngine | None) -> None:
    """Used by tests and scripts to inject a configured engine."""
    global _engine
    _engine = engine
