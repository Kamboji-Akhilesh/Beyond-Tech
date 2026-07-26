"""Supplier matching and master-data loading."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Procurement, Supplier

logger = logging.getLogger(__name__)

DEFAULT_MAX_SUPPLIERS = 10


@dataclass(slots=True)
class SupplierMatch:
    supplier: Supplier
    score: float
    reason: str


def match_suppliers(
    session: Session,
    procurement: Procurement,
    max_suppliers: int = DEFAULT_MAX_SUPPLIERS,
) -> list[SupplierMatch]:
    """Pick suppliers worth sending an RFQ to.

    Hard filters (a supplier that fails one cannot fulfil the order at all):
      * inactive
      * minimum order quantity above what we need

    Grade is a *soft* filter: a supplier that stocks adjacent grades is still
    worth asking, because they frequently offer a substitute. They rank below
    exact-grade matches.
    """
    stmt = select(Supplier).where(Supplier.active.is_(True))
    all_suppliers = list(session.execute(stmt).scalars())

    wanted_grade = (procurement.grade or "").strip().lower()
    matches: list[SupplierMatch] = []

    for supplier in all_suppliers:
        if supplier.moq_tonnes and supplier.moq_tonnes > procurement.quantity_tonnes:
            logger.debug(
                "Skipping %s: MOQ %.0ft > required %.0ft",
                supplier.code,
                supplier.moq_tonnes,
                procurement.quantity_tonnes,
            )
            continue

        grades = [g.strip().lower() for g in supplier.cotton_grades]
        reasons: list[str] = []

        if wanted_grade:
            if wanted_grade in grades:
                grade_score, grade_reason = 1.0, f"stocks grade {procurement.grade}"
            elif any(wanted_grade in g or g in wanted_grade for g in grades):
                grade_score, grade_reason = 0.7, f"stocks a grade related to {procurement.grade}"
            else:
                grade_score, grade_reason = 0.3, "may be able to offer a substitute grade"
        else:
            grade_score, grade_reason = 1.0, "no specific grade required"
        reasons.append(grade_reason)

        performance = max(0.0, min(1.0, supplier.historical_performance))
        reasons.append(f"historical performance {performance:.0%}")

        # Reward suppliers who can plausibly cover the full order alone.
        capacity_score = 1.0 if supplier.moq_tonnes <= procurement.quantity_tonnes else 0.5

        lead_score = max(0.0, 1.0 - (supplier.lead_time_days / 120.0))
        reasons.append(f"typical lead time {supplier.lead_time_days}d")

        score = round(
            0.45 * grade_score + 0.30 * performance + 0.15 * lead_score + 0.10 * capacity_score,
            4,
        )

        matches.append(
            SupplierMatch(supplier=supplier, score=score, reason="; ".join(reasons))
        )

    matches.sort(key=lambda m: (-m.score, m.supplier.lead_time_days))
    selected = matches[:max_suppliers]

    logger.info(
        "Matched %d/%d suppliers for %s: %s",
        len(selected),
        len(all_suppliers),
        procurement.reference,
        ", ".join(m.supplier.code for m in selected),
    )
    return selected


def load_suppliers_from_file(session: Session, path: Path) -> int:
    """Upsert supplier master data from a JSON file. Returns rows written."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    written = 0

    for row in payload:
        code = row["code"]
        supplier = session.execute(
            select(Supplier).where(Supplier.code == code)
        ).scalar_one_or_none()

        if supplier is None:
            supplier = Supplier(code=code)
            session.add(supplier)

        supplier.name = row["name"]
        supplier.contact_email = row["contact_email"]
        supplier.contact_name = row.get("contact_name")
        supplier.cotton_grades = row.get("cotton_grades", [])
        supplier.historical_performance = float(row.get("historical_performance", 0.5))
        supplier.moq_tonnes = float(row.get("moq_tonnes", 0))
        supplier.payment_terms = row.get("payment_terms", "Net 30")
        supplier.lead_time_days = int(row.get("lead_time_days", 30))
        supplier.location = row.get("location", "")
        supplier.active = bool(row.get("active", True))
        written += 1

    return written
