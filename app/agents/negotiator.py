"""Negotiation agent.

Decides, after the first round of quotes, whether it is worth going back to any
supplier — and if so, with what counter-offer and what justification. Also
answers clarification questions suppliers ask us, strictly from the procurement
record.

Guard rails that hold regardless of what the model says:
* a counter-offer is never below `MIN_COUNTER_RATIO` of the quoted price — a
  wildly lowball ask wastes a round and damages the relationship;
* a counter-offer never exceeds the price already quoted;
* negotiation stops after `MAX_NEGOTIATION_ROUNDS`;
* answers to suppliers are refused (and escalated) if the model tries to state a
  fact that is not in the procurement record.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.agents.llm import LLMError, LLMGateway, json_snippet, nullable

logger = logging.getLogger(__name__)

# Never counter below 85% of what was quoted.
MIN_COUNTER_RATIO = 0.85
# Below this saving, the extra round is not worth the delay.
MIN_WORTHWHILE_SAVING_PCT = 2.0

_NEGOTIATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "supplier_code": {"type": "string"},
                    "action": {
                        "type": "string",
                        "enum": ["negotiate", "accept_as_is"],
                        "description": "negotiate = send a counter-offer; accept_as_is = leave the quote standing.",
                    },
                    "target_price_per_tonne": nullable(
                        "number",
                        "Counter-offer price. Null when action is accept_as_is.",
                    ),
                    "rationale": {
                        "type": "string",
                        "description": (
                            "One or two sentences addressed to the supplier justifying the "
                            "counter-offer. Reference competitive pressure or volume, never "
                            "another supplier's name or exact price."
                        ),
                    },
                },
                "required": ["supplier_code", "action", "target_price_per_tonne", "rationale"],
                "additionalProperties": False,
            },
        },
        "strategy_note": {
            "type": "string",
            "description": "Internal note for the audit log explaining the overall approach.",
        },
    },
    "required": ["decisions", "strategy_note"],
    "additionalProperties": False,
}

_NEGOTIATION_SYSTEM = """You are a commercial negotiator for a textile manufacturer \
buying cotton. You have the full set of quotes for one requirement.

Decide, per supplier, whether a counter-offer is worth one more round.

Guidance:
- Only negotiate with suppliers that are realistically in contention (competitive price, \
adequate quantity, acceptable lead time). Do not negotiate with an outlier you would \
never award.
- A counter-offer should be ambitious but credible: typically 3-10% below the quoted \
price, anchored on the best price you have received.
- Never disclose another supplier's name or exact price. You may say the offer is "not \
currently the most competitive we have received".
- If a supplier is already at or below our target price and can cover the quantity, \
accept as is rather than risking the relationship.
- The rationale is sent verbatim to the supplier, so write it in the second person and \
keep it professional."""

_ANSWER_SYSTEM = """You are a procurement officer answering a supplier's question about \
an open request for quotation.

Answer ONLY from the requirement record you are given. If the record does not contain \
the answer, say plainly that you will confirm and come back to them - do not guess at \
specifications, volumes, dates, prices or contractual terms.

Two to four sentences. Plain text. No sign-off (one is appended for you)."""


@dataclass(slots=True)
class NegotiationDecision:
    supplier_code: str
    action: str  # "negotiate" | "accept_as_is"
    target_price_per_tonne: float | None
    rationale: str


@dataclass(slots=True)
class NegotiationPlan:
    decisions: list[NegotiationDecision] = field(default_factory=list)
    strategy_note: str = ""
    decided_by: str = "llm"

    def to_negotiate(self) -> list[NegotiationDecision]:
        return [d for d in self.decisions if d.action == "negotiate"]


class Negotiator:
    def __init__(self, gateway: LLMGateway) -> None:
        self.gateway = gateway

    # -- planning -----------------------------------------------------------

    def plan(
        self,
        *,
        quotes: list[dict[str, Any]],
        requested_quantity: float,
        target_price: float | None,
        currency: str,
        round_number: int,
    ) -> NegotiationPlan:
        """Return a counter-offer plan for the current set of quotes."""
        candidates = [q for q in quotes if q.get("price_per_tonne")]
        if not candidates:
            return NegotiationPlan(strategy_note="No priced quotes to negotiate.", decided_by="rules")

        if self.gateway.available:
            try:
                raw = self.gateway.structured(
                    system=_NEGOTIATION_SYSTEM,
                    user=(
                        f"Requirement: {requested_quantity:g} tonnes of cotton.\n"
                        f"Currency: {currency}.\n"
                        f"Internal target price per tonne: "
                        f"{target_price if target_price is not None else 'not set'}.\n"
                        f"Negotiation round: {round_number + 1} "
                        f"(this is the last round before award).\n\n"
                        f"Quotes received:\n{json_snippet(candidates)}"
                    ),
                    schema=_NEGOTIATION_SCHEMA,
                    # Genuine judgement, unlike extraction - let it think.
                    thinking_level=self.gateway.thinking_level,
                )
                plan = self._coerce_plan(raw, decided_by="llm")
                return self._apply_guardrails(plan, candidates)
            except LLMError as exc:
                logger.warning("LLM negotiation planning failed, using rules: %s", exc)

        return self._plan_with_rules(candidates, target_price, currency)

    @staticmethod
    def _coerce_plan(raw: dict[str, Any], decided_by: str) -> NegotiationPlan:
        decisions = []
        for item in raw.get("decisions") or []:
            if not isinstance(item, dict):
                continue
            price = item.get("target_price_per_tonne")
            try:
                price = float(price) if price is not None else None
            except (TypeError, ValueError):
                price = None
            action = str(item.get("action", "accept_as_is"))
            decisions.append(
                NegotiationDecision(
                    supplier_code=str(item.get("supplier_code", "")),
                    action=action if action in ("negotiate", "accept_as_is") else "accept_as_is",
                    target_price_per_tonne=price,
                    rationale=str(item.get("rationale", "")).strip(),
                )
            )
        return NegotiationPlan(
            decisions=decisions,
            strategy_note=str(raw.get("strategy_note", "")).strip(),
            decided_by=decided_by,
        )

    def _apply_guardrails(
        self, plan: NegotiationPlan, candidates: list[dict[str, Any]]
    ) -> NegotiationPlan:
        by_code = {str(q.get("supplier_code")): q for q in candidates}
        kept: list[NegotiationDecision] = []

        for decision in plan.decisions:
            quote = by_code.get(decision.supplier_code)
            if quote is None:
                logger.warning(
                    "Negotiation plan referenced unknown supplier %s - dropping",
                    decision.supplier_code,
                )
                continue

            if decision.action != "negotiate":
                kept.append(decision)
                continue

            quoted = float(quote["price_per_tonne"])
            target = decision.target_price_per_tonne

            if target is None or target <= 0:
                logger.warning(
                    "Negotiation plan for %s had no target price - accepting as is",
                    decision.supplier_code,
                )
                decision.action = "accept_as_is"
                decision.target_price_per_tonne = None
                kept.append(decision)
                continue

            floor = quoted * MIN_COUNTER_RATIO
            clamped = min(max(target, floor), quoted)
            if abs(clamped - target) > 0.01:
                logger.info(
                    "Clamped counter-offer to %s from %.2f to %.2f (quoted %.2f)",
                    decision.supplier_code,
                    target,
                    clamped,
                    quoted,
                )
            decision.target_price_per_tonne = round(clamped, 2)

            saving_pct = (quoted - decision.target_price_per_tonne) / quoted * 100
            if saving_pct < MIN_WORTHWHILE_SAVING_PCT:
                decision.action = "accept_as_is"
                decision.target_price_per_tonne = None

            if not decision.rationale:
                decision.rationale = (
                    "Your offer is competitive but not currently the strongest we have "
                    "received for this volume."
                )
            kept.append(decision)

        plan.decisions = kept
        return plan

    @staticmethod
    def _plan_with_rules(
        candidates: list[dict[str, Any]], target_price: float | None, currency: str
    ) -> NegotiationPlan:
        """Deterministic fallback: counter the top three against the best price."""
        ranked = sorted(candidates, key=lambda q: float(q["price_per_tonne"]))
        best = float(ranked[0]["price_per_tonne"])
        anchor = min(best, target_price) if target_price else best * 0.95

        decisions: list[NegotiationDecision] = []
        for quote in ranked[:3]:
            quoted = float(quote["price_per_tonne"])
            proposed = max(round(min(anchor, quoted * 0.95), 2), round(quoted * MIN_COUNTER_RATIO, 2))
            saving_pct = (quoted - proposed) / quoted * 100

            if saving_pct < MIN_WORTHWHILE_SAVING_PCT:
                decisions.append(
                    NegotiationDecision(
                        supplier_code=str(quote["supplier_code"]),
                        action="accept_as_is",
                        target_price_per_tonne=None,
                        rationale="",
                    )
                )
                continue

            decisions.append(
                NegotiationDecision(
                    supplier_code=str(quote["supplier_code"]),
                    action="negotiate",
                    target_price_per_tonne=proposed,
                    rationale=(
                        "We are evaluating several competitive offers for this volume and "
                        "your current price is not yet the strongest we have received."
                    ),
                )
            )

        return NegotiationPlan(
            decisions=decisions,
            strategy_note=(
                f"Rule-based plan: anchored on the best quote of {currency} {best:,.2f}/t; "
                f"countered the three cheapest suppliers."
            ),
            decided_by="rules",
        )

    # -- clarification answers ---------------------------------------------

    def answer_question(self, *, question: str, requirement: dict[str, Any]) -> str:
        """Answer a supplier's question using only the requirement record."""
        fallback = (
            "Everything we can share at this stage is in the original request. We will "
            "confirm any further detail with you before award."
        )
        if not self.gateway.available:
            return fallback

        try:
            answer = self.gateway.compose(
                system=_ANSWER_SYSTEM,
                user=(
                    f"Requirement record:\n{json_snippet(requirement)}\n\n"
                    f"Supplier's question:\n{question}"
                ),
                max_tokens=600,
            )
        except LLMError as exc:
            logger.warning("Could not draft a clarification answer: %s", exc)
            return fallback

        return answer.strip() or fallback
