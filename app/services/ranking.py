"""Supplier ranking and award allocation.

Ranking is deliberately **deterministic**, not model-driven. The same set of
quotes must always produce the same award, and a buyer must be able to read the
score breakdown and see exactly why a supplier won. The LLM's job is reading
emails and negotiating; the spend decision is arithmetic.

Score = weighted sum of five normalised criteria, each in [0, 1]:

    price       0.40   lower is better, normalised across the quote set
    coverage    0.15   fraction of the requested quantity the supplier can supply
    lead time   0.15   lower is better
    performance 0.20   historical delivery/quality record
    payment     0.10   longer credit is better; advance payment is penalised
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

WEIGHTS = {
    "price": 0.40,
    "coverage": 0.15,
    "lead_time": 0.15,
    "performance": 0.20,
    "payment_terms": 0.10,
}

# Credit period beyond which extra days stop adding value.
PAYMENT_TERMS_CAP_DAYS = 90
# Lead time beyond which a supplier scores zero on that criterion.
LEAD_TIME_CAP_DAYS = 120


@dataclass(slots=True)
class Candidate:
    """A quote plus the supplier context needed to score it."""

    thread_id: int
    supplier_code: str
    supplier_name: str
    quote_id: int
    price_per_tonne: float
    quantity_tonnes: float
    lead_time_days: int | None
    payment_terms: str | None
    moq_tonnes: float | None
    historical_performance: float
    extraction_confidence: float = 1.0


@dataclass(slots=True)
class ScoredCandidate:
    candidate: Candidate
    score: float
    breakdown: dict[str, float]
    disqualified: bool = False
    disqualification_reason: str | None = None


@dataclass(slots=True)
class Allocation:
    thread_id: int
    supplier_code: str
    supplier_name: str
    quote_id: int
    quantity_tonnes: float
    price_per_tonne: float
    total_value: float


@dataclass(slots=True)
class AwardPlan:
    allocations: list[Allocation] = field(default_factory=list)
    ranked: list[ScoredCandidate] = field(default_factory=list)
    covered_quantity: float = 0.0
    requested_quantity: float = 0.0
    total_value: float = 0.0
    is_split: bool = False
    shortfall: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def is_fully_covered(self) -> bool:
        # Tolerate float noise on a quantity comparison.
        return self.shortfall <= 1e-6

    @property
    def has_award(self) -> bool:
        return bool(self.allocations)


def parse_payment_term_days(terms: str | None) -> int:
    """Turn free-text payment terms into an effective credit period in days.

    Advance payment is negative credit, so it is scored below cash-on-delivery.
    Unrecognised terms fall back to 30 days, the market default.
    """
    if not terms:
        return 30

    text = terms.lower()

    advance = re.search(r"(\d{1,3})\s*%\s*(?:advance|in advance|upfront|prepay)", text)
    if advance:
        pct = min(100, int(advance.group(1)))
        # 100% advance -> -30 days; 30% advance -> -9 days.
        return int(-30 * pct / 100)

    net = re.search(r"net\s*(\d{1,3})", text)
    if net:
        return int(net.group(1))

    days = re.search(r"(\d{1,3})\s*days?", text)
    if days:
        return int(days.group(1))

    if "letter of credit" in text or re.search(r"\blc\b", text):
        return 45
    if "cash against documents" in text or "cad" in text:
        return 15
    if "advance" in text or "prepayment" in text:
        return -30
    if "on delivery" in text or "cod" in text:
        return 0

    return 30


def _ratio_to_best(value: float, values: list[float], floor: float = 1e-9) -> float:
    """Score a lower-is-better criterion as `best / value`, in (0, 1].

    Deliberately *not* min-max normalisation. Min-max rescales whatever spread
    happens to be present, so with two quotes 2% apart the cheaper one takes the
    full 0.40 price weight and the other takes zero — a rounding difference
    decides the award. A ratio keeps the score proportional to the real economic
    difference: 2% cheaper scores 2% better.
    """
    best = min(values)
    if value <= floor:
        return 1.0
    return max(0.0, min(1.0, best / value))


def score_candidates(
    candidates: list[Candidate], requested_quantity: float
) -> list[ScoredCandidate]:
    """Score and rank candidates, best first."""
    if not candidates:
        return []

    eligible: list[Candidate] = []
    disqualified: list[ScoredCandidate] = []

    for candidate in candidates:
        if candidate.price_per_tonne is None or candidate.price_per_tonne <= 0:
            disqualified.append(
                ScoredCandidate(candidate, 0.0, {}, True, "No usable price quoted.")
            )
            continue
        if candidate.quantity_tonnes is None or candidate.quantity_tonnes <= 0:
            disqualified.append(
                ScoredCandidate(candidate, 0.0, {}, True, "No usable quantity quoted.")
            )
            continue
        if candidate.moq_tonnes and candidate.moq_tonnes > requested_quantity:
            disqualified.append(
                ScoredCandidate(
                    candidate,
                    0.0,
                    {},
                    True,
                    f"Minimum order quantity {candidate.moq_tonnes:g}t exceeds the "
                    f"{requested_quantity:g}t we need.",
                )
            )
            continue
        eligible.append(candidate)

    if not eligible:
        return disqualified

    prices = [c.price_per_tonne for c in eligible]
    lead_times = [
        float(c.lead_time_days) if c.lead_time_days is not None else float(LEAD_TIME_CAP_DAYS)
        # A "zero day" lead time is a parsing artefact, not a real offer.
        for c in eligible
    ]
    lead_times = [max(1.0, min(value, float(LEAD_TIME_CAP_DAYS))) for value in lead_times]
    credit_days = [float(parse_payment_term_days(c.payment_terms)) for c in eligible]

    scored: list[ScoredCandidate] = []
    for index, candidate in enumerate(eligible):
        breakdown = {
            "price": _ratio_to_best(candidate.price_per_tonne, prices),
            "coverage": min(1.0, candidate.quantity_tonnes / requested_quantity)
            if requested_quantity > 0
            else 0.0,
            "lead_time": _ratio_to_best(lead_times[index], lead_times),
            "performance": max(0.0, min(1.0, candidate.historical_performance)),
            "payment_terms": max(
                0.0,
                min(1.0, (credit_days[index] + 30) / (PAYMENT_TERMS_CAP_DAYS + 30)),
            ),
        }

        total = sum(WEIGHTS[key] * value for key, value in breakdown.items())

        # A quote we are unsure we read correctly should not beat one we are
        # sure about on a hair's-breadth margin.
        confidence_factor = 0.85 + 0.15 * max(0.0, min(1.0, candidate.extraction_confidence))
        total *= confidence_factor
        breakdown["confidence_factor"] = round(confidence_factor, 4)

        scored.append(
            ScoredCandidate(
                candidate=candidate,
                score=round(total, 6),
                breakdown={k: round(v, 4) for k, v in breakdown.items()},
            )
        )

    scored.sort(key=lambda s: (-s.score, s.candidate.price_per_tonne))
    return scored + disqualified


def build_award_plan(
    candidates: list[Candidate],
    requested_quantity: float,
    allow_split: bool = True,
) -> AwardPlan:
    """Rank candidates and allocate quantity, splitting across suppliers if needed."""
    ranked = score_candidates(candidates, requested_quantity)
    plan = AwardPlan(ranked=ranked, requested_quantity=requested_quantity)

    eligible = [s for s in ranked if not s.disqualified]
    if not eligible:
        plan.shortfall = requested_quantity
        plan.notes.append("No eligible quotes to award.")
        return plan

    best = eligible[0]

    # Happy path: the top-ranked supplier covers the whole requirement.
    if best.candidate.quantity_tonnes >= requested_quantity:
        plan.allocations.append(_allocate(best, requested_quantity))
    elif not allow_split:
        # Split awards are disabled, so take the best partial cover and flag it.
        allocated = min(best.candidate.quantity_tonnes, requested_quantity)
        plan.allocations.append(_allocate(best, allocated))
        plan.notes.append(
            "Split award disabled; awarded the best single partial offer. "
            "The remaining quantity needs a new sourcing round."
        )
    else:
        remaining = requested_quantity
        for scored in eligible:
            if remaining <= 1e-6:
                break
            take = min(scored.candidate.quantity_tonnes, remaining)
            moq = scored.candidate.moq_tonnes or 0.0
            if take < moq:
                # Cannot honour this supplier's minimum with what is left.
                continue
            plan.allocations.append(_allocate(scored, take))
            remaining -= take

        if len(plan.allocations) > 1:
            plan.is_split = True
            plan.notes.append(
                f"No single supplier could cover {requested_quantity:g}t; the award is "
                f"split across {len(plan.allocations)} suppliers."
            )

    plan.covered_quantity = sum(a.quantity_tonnes for a in plan.allocations)
    plan.total_value = sum(a.total_value for a in plan.allocations)
    plan.shortfall = max(0.0, requested_quantity - plan.covered_quantity)

    if plan.shortfall > 1e-6:
        plan.notes.append(
            f"Shortfall of {plan.shortfall:g}t against the requested "
            f"{requested_quantity:g}t - flagged for the production manager."
        )

    return plan


def _allocate(scored: ScoredCandidate, quantity: float) -> Allocation:
    candidate = scored.candidate
    return Allocation(
        thread_id=candidate.thread_id,
        supplier_code=candidate.supplier_code,
        supplier_name=candidate.supplier_name,
        quote_id=candidate.quote_id,
        quantity_tonnes=round(quantity, 4),
        price_per_tonne=candidate.price_per_tonne,
        total_value=round(quantity * candidate.price_per_tonne, 2),
    )
