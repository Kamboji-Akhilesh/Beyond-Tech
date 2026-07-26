"""Reply-parsing agent: turn a supplier's free-text email into structured data.

Gemini does the reading (it handles prose, tables, and PDF-extracted text), but
its output is never trusted blind:

* strict tool use pins the JSON shape;
* every number is **grounded** — it must actually appear in the source text, or
  confidence is reduced and the field flagged;
* if the model is unavailable, a regex extractor takes over so the workflow
  still progresses.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.agents.llm import LLMError, LLMGateway, nullable
from app.domain.enums import ReplyIntent

logger = logging.getLogger(__name__)

REQUIRED_QUOTE_FIELDS = ("price_per_tonne", "quantity_tonnes", "lead_time_days")

_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": [intent.value for intent in ReplyIntent],
            "description": "What this email is primarily doing.",
        },
        "price_per_tonne": nullable(
            "number",
            "Unit price per tonne. If the supplier quoted a total, divide by the "
            "offered quantity. Null if no price is stated.",
        ),
        "currency": nullable("string", "ISO code, e.g. USD, INR."),
        "quantity_tonnes": nullable(
            "number", "Quantity the supplier can actually supply, in tonnes."
        ),
        "lead_time_days": nullable(
            "integer", "Delivery lead time in days. Convert weeks/months to days."
        ),
        "payment_terms": nullable(
            "string",
            "Verbatim payment terms, e.g. 'Net 45', '30% advance, 70% on delivery'.",
        ),
        "moq_tonnes": nullable("number", "Minimum order quantity in tonnes."),
        "grade": nullable("string", "Cotton grade offered."),
        "valid_until": nullable("string", "Quote validity date as written."),
        "clarification_question": nullable(
            "string", "The question the supplier is asking us, if any."
        ),
        "decline_reason": nullable(
            "string", "Why the supplier declined, if they declined."
        ),
        "confidence": {
            "type": "number",
            "description": "0.0-1.0 confidence that the extracted commercial terms are correct.",
        },
        "missing_fields": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Names of commercially important fields the email does not state.",
        },
        "notes": nullable(
            "string",
            "Anything a buyer should know: conditions, caveats, partial availability.",
        ),
    },
    "required": [
        "intent",
        "price_per_tonne",
        "currency",
        "quantity_tonnes",
        "lead_time_days",
        "payment_terms",
        "moq_tonnes",
        "grade",
        "valid_until",
        "clarification_question",
        "decline_reason",
        "confidence",
        "missing_fields",
        "notes",
    ],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = """You are a procurement analyst for a textile manufacturer. You read \
emails from cotton suppliers and extract the commercial terms exactly as written.

Rules:
- Never invent a number. If the email does not state a value, return null for it and \
list the field name in missing_fields.
- Normalise units: convert prices to per-tonne (1 tonne = 1000 kg = 10 quintals), \
quantities to tonnes, and lead times to days.
- If the supplier can only supply part of the requested quantity, put the quantity they \
CAN supply in quantity_tonnes and explain in notes.
- If the email both quotes and asks a question, classify intent by what the buyer must \
act on: a quote with a minor caveat is a quote; a request for information the supplier \
needs before quoting is clarification_question.
- revised_quote means the supplier is restating terms after a negotiation round.
- Set confidence below 0.6 when the email is ambiguous, contradictory, or when the \
numbers come from an attachment you could not fully read."""


@dataclass(slots=True)
class ExtractionResult:
    intent: ReplyIntent
    price_per_tonne: float | None = None
    currency: str | None = None
    quantity_tonnes: float | None = None
    lead_time_days: int | None = None
    payment_terms: str | None = None
    moq_tonnes: float | None = None
    grade: str | None = None
    valid_until: str | None = None
    clarification_question: str | None = None
    decline_reason: str | None = None
    confidence: float = 0.0
    missing_fields: list[str] = field(default_factory=list)
    notes: str | None = None
    extracted_by: str = "llm"

    @property
    def has_quote_terms(self) -> bool:
        return self.price_per_tonne is not None and self.quantity_tonnes is not None

    @property
    def is_actionable_quote(self) -> bool:
        return (
            self.intent in (ReplyIntent.QUOTE, ReplyIntent.REVISED_QUOTE)
            and self.has_quote_terms
        )


class QuoteExtractor:
    def __init__(self, gateway: LLMGateway) -> None:
        self.gateway = gateway

    def extract(
        self,
        *,
        email_text: str,
        subject: str,
        requested_quantity: float,
        requested_grade: str | None,
        currency: str,
        conversation_summary: str = "",
        attachment_notes: str = "",
    ) -> ExtractionResult:
        if self.gateway.available:
            try:
                raw = self._extract_with_llm(
                    email_text=email_text,
                    subject=subject,
                    requested_quantity=requested_quantity,
                    requested_grade=requested_grade,
                    currency=currency,
                    conversation_summary=conversation_summary,
                    attachment_notes=attachment_notes,
                )
                result = self._coerce(raw, extracted_by="llm")
                return self._ground(result, email_text)
            except LLMError as exc:
                logger.warning("LLM extraction failed, using rule-based fallback: %s", exc)

        return self._extract_with_rules(email_text, currency)

    # -- LLM path -----------------------------------------------------------

    def _extract_with_llm(
        self,
        *,
        email_text: str,
        subject: str,
        requested_quantity: float,
        requested_grade: str | None,
        currency: str,
        conversation_summary: str,
        attachment_notes: str,
    ) -> dict[str, Any]:
        context = [
            f"We asked for: {requested_quantity} tonnes of cotton"
            + (f", grade {requested_grade}" if requested_grade else ""),
            f"Our quoting currency: {currency}",
        ]
        if conversation_summary:
            context.append(f"Conversation so far:\n{conversation_summary}")
        if attachment_notes:
            context.append(f"Attachment notes: {attachment_notes}")

        user = (
            "\n".join(context)
            + f"\n\nSupplier email subject: {subject}\n\n"
            + "Supplier email body (including any text recovered from attachments):\n"
            + "<<<EMAIL>>>\n"
            + email_text.strip()
            + "\n<<<END EMAIL>>>"
        )

        return self.gateway.structured(
            system=_SYSTEM_PROMPT,
            user=user,
            schema=_EXTRACTION_SCHEMA,
        )

    @staticmethod
    def _coerce(raw: dict[str, Any], extracted_by: str) -> ExtractionResult:
        def as_float(key: str) -> float | None:
            value = raw.get(key)
            try:
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        def as_int(key: str) -> int | None:
            value = as_float(key)
            return int(round(value)) if value is not None else None

        def as_str(key: str) -> str | None:
            value = raw.get(key)
            if value is None:
                return None
            text = str(value).strip()
            return text or None

        try:
            intent = ReplyIntent(str(raw.get("intent", "unknown")))
        except ValueError:
            intent = ReplyIntent.UNKNOWN

        confidence = as_float("confidence") or 0.0
        missing = raw.get("missing_fields") or []
        if not isinstance(missing, list):
            missing = []

        return ExtractionResult(
            intent=intent,
            price_per_tonne=as_float("price_per_tonne"),
            currency=as_str("currency"),
            quantity_tonnes=as_float("quantity_tonnes"),
            lead_time_days=as_int("lead_time_days"),
            payment_terms=as_str("payment_terms"),
            moq_tonnes=as_float("moq_tonnes"),
            grade=as_str("grade"),
            valid_until=as_str("valid_until"),
            clarification_question=as_str("clarification_question"),
            decline_reason=as_str("decline_reason"),
            confidence=max(0.0, min(1.0, confidence)),
            missing_fields=[str(item) for item in missing],
            notes=as_str("notes"),
            extracted_by=extracted_by,
        )

    # -- grounding ----------------------------------------------------------

    @staticmethod
    def _ground(result: ExtractionResult, email_text: str) -> ExtractionResult:
        """Verify that extracted numbers actually occur in the source text.

        Catches the failure mode where a model carries a number over from the
        RFQ we sent (our target price) instead of the supplier's answer.
        """
        # Compare numerically, not as strings: "1,845.00" in the email and
        # 1845.0 from the model are the same number written differently.
        found: set[float] = set()
        for token in re.findall(r"\d[\d,]*(?:\.\d+)?", email_text):
            try:
                found.add(float(token.replace(",", "")))
            except ValueError:
                continue

        def is_grounded(value: float | None) -> bool:
            if value is None:
                return True
            return any(abs(value - candidate) <= 0.01 for candidate in found)

        ungrounded = [
            name
            for name, value in (
                ("price_per_tonne", result.price_per_tonne),
                ("quantity_tonnes", result.quantity_tonnes),
                ("lead_time_days", float(result.lead_time_days) if result.lead_time_days else None),
            )
            if not is_grounded(value)
        ]

        if ungrounded:
            logger.warning("Ungrounded extracted values %s - lowering confidence", ungrounded)
            result.confidence = min(result.confidence, 0.45)
            note = f"Values not found verbatim in the email: {', '.join(ungrounded)}."
            result.notes = f"{result.notes} {note}".strip() if result.notes else note

        return result

    # -- deterministic fallback --------------------------------------------

    @staticmethod
    def _extract_with_rules(text: str, default_currency: str) -> ExtractionResult:
        """Regex extractor used when Gemini is unavailable.

        Deliberately conservative: it reports low confidence so the workflow
        treats these quotes as needing a clarification round rather than
        awarding a purchase order off a regex match.
        """
        lowered = text.lower()

        price = _first_float(
            text,
            r"(?:usd|inr|\$|rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(?:usd|inr)?\s*(?:/|per\s+)\s*(?:mt|tonne|ton|metric\s+ton)",
            r"(?:price|rate)[^\d\n]{0,30}([\d,]+(?:\.\d+)?)",
        )
        quantity = _first_float(
            text,
            r"([\d,]+(?:\.\d+)?)\s*(?:mt|tonnes?|tons?|metric\s+tons?)\b",
        )
        lead_time = _first_float(text, r"([\d,]+)\s*(?:days?|working\s+days?)")
        lead_weeks = _first_float(text, r"([\d,]+)\s*weeks?")
        if lead_time is None and lead_weeks is not None:
            lead_time = lead_weeks * 7

        payment_match = re.search(
            r"(net\s*\d+|\d+\s*%\s*advance[^.\n]{0,60}|letter\s+of\s+credit[^.\n]{0,40}|\blc\b[^.\n]{0,40}|cash\s+against\s+documents)",
            text,
            re.IGNORECASE,
        )
        moq = _first_float(text, r"(?:moq|minimum\s+order)[^\d\n]{0,20}([\d,]+(?:\.\d+)?)")

        if any(word in lowered for word in ("we confirm", "confirmed", "accept the po", "po accepted")):
            intent = ReplyIntent.PO_CONFIRMATION
        elif any(word in lowered for word in ("decline", "unable to supply", "cannot supply", "regret")):
            intent = ReplyIntent.DECLINE
        elif "?" in text and price is None:
            intent = ReplyIntent.CLARIFICATION_QUESTION
        elif price is not None:
            intent = ReplyIntent.QUOTE
        else:
            intent = ReplyIntent.UNKNOWN

        missing = [
            name
            for name, value in (
                ("price_per_tonne", price),
                ("quantity_tonnes", quantity),
                ("lead_time_days", lead_time),
            )
            if value is None
        ]

        question = None
        if intent is ReplyIntent.CLARIFICATION_QUESTION:
            sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if "?" in s]
            question = sentences[0] if sentences else None

        return ExtractionResult(
            intent=intent,
            price_per_tonne=price,
            currency=default_currency,
            quantity_tonnes=quantity,
            lead_time_days=int(lead_time) if lead_time is not None else None,
            payment_terms=payment_match.group(1).strip() if payment_match else None,
            moq_tonnes=moq,
            clarification_question=question,
            confidence=0.5 if not missing else 0.3,
            missing_fields=missing,
            notes="Parsed by the rule-based fallback (Gemini unavailable).",
            extracted_by="rules",
        )


def _first_float(text: str, *patterns: str) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except (TypeError, ValueError):
                continue
    return None
