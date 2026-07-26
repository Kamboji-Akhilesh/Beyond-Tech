"""FastAPI application.

The API is a thin control surface: it creates procurement requests, exposes the
state the workflow engine has reached, and lets an operator inspect the task
queue and audit trail. It never drives the workflow itself — that is the
engine's job, and it keeps running whether or not anyone is calling the API.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import get_session_factory, init_db
from app.db.models import Procurement, Supplier, SupplierThread
from app.domain.schemas import (
    CancelProcurementRequest,
    CreateProcurementRequest,
    GenericResponse,
    ProcurementSummary,
    SupplierResponse,
)
from app.logging_config import configure_logging
from app.services import procurement as procurement_service
from app.services.suppliers import load_suppliers_from_file
from app.settings import PROJECT_ROOT, get_settings
from app.workflow.engine import WorkflowEngine, get_engine_instance

logger = logging.getLogger(__name__)


def get_db() -> Session:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    init_db()

    # Seed supplier master data on first boot so the demo works out of the box.
    with get_session_factory()() as session:
        if session.execute(select(Supplier).limit(1)).scalar_one_or_none() is None:
            seed_file = PROJECT_ROOT / "data" / "suppliers.json"
            if seed_file.exists():
                count = load_suppliers_from_file(session, seed_file)
                session.commit()
                logger.info("Seeded %d suppliers from %s", count, seed_file.name)

    engine: WorkflowEngine = get_engine_instance()
    engine.start()
    app.state.engine = engine

    try:
        yield
    finally:
        engine.stop()


app = FastAPI(
    title="Agentic Procurement Workflow",
    version="1.0.0",
    description=(
        "An AI agent that runs procurement end to end: matches suppliers, emails RFQs, "
        "parses replies, negotiates, ranks, issues a purchase order and closes out on "
        "confirmation. All supplier communication happens over email."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# health & stats
# ---------------------------------------------------------------------------


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    settings = get_settings()
    engine = get_engine_instance()
    return {
        "status": "ok",
        "email_mode": settings.email_mode,
        "llm": "gemini:" + settings.llm_model if engine.gateway.available else "rule-based fallback",
    }


@app.get("/stats", tags=["ops"])
def stats(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Counters across the whole system — useful as a smoke test after a run."""
    return procurement_service.system_stats(db)


# ---------------------------------------------------------------------------
# suppliers
# ---------------------------------------------------------------------------


@app.get("/suppliers", response_model=list[SupplierResponse], tags=["suppliers"])
def list_suppliers(db: Session = Depends(get_db)) -> list[SupplierResponse]:
    suppliers = db.execute(select(Supplier).order_by(Supplier.code)).scalars()
    return [
        SupplierResponse(
            id=s.id,
            code=s.code,
            name=s.name,
            contact_email=s.contact_email,
            contact_name=s.contact_name,
            cotton_grades=s.cotton_grades,
            historical_performance=s.historical_performance,
            moq_tonnes=s.moq_tonnes,
            payment_terms=s.payment_terms,
            lead_time_days=s.lead_time_days,
            location=s.location,
            active=s.active,
        )
        for s in suppliers
    ]


@app.post("/suppliers/reload", response_model=GenericResponse, tags=["suppliers"])
def reload_suppliers(db: Session = Depends(get_db)) -> GenericResponse:
    path = Path(PROJECT_ROOT / "data" / "suppliers.json")
    if not path.exists():
        raise HTTPException(status_code=404, detail="data/suppliers.json not found")
    count = load_suppliers_from_file(db, path)
    db.commit()
    return GenericResponse(detail=f"Loaded {count} suppliers", data={"count": count})


# ---------------------------------------------------------------------------
# procurements
# ---------------------------------------------------------------------------


@app.post("/procurements", status_code=201, tags=["procurements"])
def create_procurement(
    payload: CreateProcurementRequest, db: Session = Depends(get_db)
) -> dict[str, Any]:
    """Create a request. The workflow starts immediately in the background."""
    procurement = procurement_service.create_procurement(
        db,
        material=payload.material,
        grade=payload.grade,
        quantity_tonnes=payload.quantity_tonnes,
        currency=payload.currency,
        target_price_per_tonne=payload.target_price_per_tonne,
        required_by=payload.required_by,
        delivery_location=payload.delivery_location,
        notes=payload.notes,
        requester=payload.requester,
        allow_split_award=payload.allow_split_award,
    )
    db.commit()
    logger.info("Created procurement %s", procurement.reference)
    return procurement_service.procurement_detail(db, procurement)


@app.get("/procurements", response_model=list[ProcurementSummary], tags=["procurements"])
def list_procurements(
    state: str | None = Query(default=None, description="Filter by workflow state"),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[ProcurementSummary]:
    stmt = select(Procurement).order_by(Procurement.id.desc()).limit(limit)
    if state:
        stmt = stmt.where(Procurement.state == state)
    return [
        ProcurementSummary(**procurement_service.procurement_summary(p))
        for p in db.execute(stmt).scalars()
    ]


def _load(db: Session, reference: str) -> Procurement:
    procurement = db.execute(
        select(Procurement).where(Procurement.reference == reference)
    ).scalar_one_or_none()
    if procurement is None:
        raise HTTPException(status_code=404, detail=f"Procurement {reference} not found")
    return procurement


@app.get("/procurements/{reference}", tags=["procurements"])
def get_procurement(reference: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return procurement_service.procurement_detail(db, _load(db, reference))


@app.get("/procurements/{reference}/audit", tags=["procurements"])
def get_audit_trail(reference: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Full, append-only history of everything the agent did and why."""
    procurement = _load(db, reference)
    return procurement_service.audit_timeline(db, procurement.id)


@app.get("/procurements/{reference}/tasks", tags=["procurements"])
def get_tasks(reference: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Durable task queue for this procurement, including retries and failures."""
    procurement = _load(db, reference)
    return procurement_service.task_snapshot(db, procurement.id)


@app.get("/procurements/{reference}/threads/{thread_id}", tags=["procurements"])
def get_thread_conversation(
    reference: str, thread_id: int, db: Session = Depends(get_db)
) -> dict[str, Any]:
    """The complete email conversation with one supplier."""
    procurement = _load(db, reference)
    thread = db.get(SupplierThread, thread_id)
    if thread is None or thread.procurement_id != procurement.id:
        raise HTTPException(status_code=404, detail="Thread not found on this procurement")

    return {
        "thread_id": thread.id,
        "supplier": {
            "code": thread.supplier.code,
            "name": thread.supplier.name,
            "email": thread.supplier.contact_email,
        },
        "state": thread.state,
        "thread_token": thread.thread_token,
        "known_addresses": thread.known_addresses,
        "messages": procurement_service.thread_conversation(db, thread),
    }


@app.post("/procurements/{reference}/cancel", response_model=GenericResponse, tags=["procurements"])
def cancel_procurement(
    reference: str, payload: CancelProcurementRequest, db: Session = Depends(get_db)
) -> GenericResponse:
    procurement = _load(db, reference)
    procurement_service.cancel_procurement(db, procurement, payload.reason)
    db.commit()
    return GenericResponse(detail=f"{reference} cancelled")


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


@app.exception_handler(ValueError)
async def value_error_handler(_request, exc: ValueError) -> JSONResponse:  # pragma: no cover
    return JSONResponse(status_code=400, content={"detail": str(exc)})
