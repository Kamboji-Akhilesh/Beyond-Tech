"""Identity-resolution agent — last resort for orphaned replies.

Deterministic matching (subject token, In-Reply-To, known address) resolves
almost every reply. This agent handles the residue: a supplier replies from a
personal mailbox with a fresh compose window and only the RFQ reference typed
in the body.

It is deliberately conservative. Below `MIN_CONFIDENCE` the message is parked
for human review rather than attached to a guessed thread — attaching a quote
to the wrong supplier is far worse than leaving it unmatched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app.agents.llm import LLMError, LLMGateway, json_snippet, nullable

logger = logging.getLogger(__name__)

MIN_CONFIDENCE = 0.75

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thread_id": nullable(
            "integer", "The id of the matching thread, or null if none match."
        ),
        "confidence": {"type": "number", "description": "0.0-1.0."},
        "reasoning": {"type": "string", "description": "Brief justification for the audit log."},
    },
    "required": ["thread_id", "confidence", "reasoning"],
    "additionalProperties": False,
}

_SYSTEM = """You match an incoming supplier email to an open request-for-quotation \
conversation.

You are given the email and a list of open conversations, each with the supplier's name, \
company domain, the RFQ reference and the quantity requested.

Match on hard evidence only: an RFQ reference or thread token quoted in the body, the \
sender's email domain matching the supplier's, the supplier signing off with their \
company name, or a quantity/grade that is unique to one conversation.

Do NOT match on weak signals such as "this email is about cotton" or a similar quantity \
when several conversations are open. If you are not confident, return thread_id null. An \
unmatched email is reviewed by a human; a wrongly matched one contaminates a supplier's \
commercial record."""


@dataclass(slots=True)
class IdentityMatch:
    thread_id: int | None
    confidence: float
    reasoning: str

    @property
    def is_confident(self) -> bool:
        return self.thread_id is not None and self.confidence >= MIN_CONFIDENCE


class IdentityResolver:
    def __init__(self, gateway: LLMGateway) -> None:
        self.gateway = gateway

    def resolve(
        self,
        *,
        from_address: str,
        subject: str,
        body: str,
        candidates: list[dict[str, Any]],
    ) -> IdentityMatch:
        if not candidates:
            return IdentityMatch(None, 0.0, "No open conversations to match against.")

        if not self.gateway.available:
            return self._resolve_by_domain(from_address, candidates)

        try:
            raw = self.gateway.structured(
                system=_SYSTEM,
                user=(
                    f"Incoming email\nFrom: {from_address}\nSubject: {subject}\n\n"
                    f"Body:\n<<<EMAIL>>>\n{body[:6000]}\n<<<END EMAIL>>>\n\n"
                    f"Open conversations:\n{json_snippet(candidates)}"
                ),
                schema=_SCHEMA,
                # Weighing evidence across candidate threads is a judgement call.
                thinking_level=self.gateway.thinking_level,
            )
        except LLMError as exc:
            logger.warning("Identity resolution via LLM failed: %s", exc)
            return self._resolve_by_domain(from_address, candidates)

        thread_id = raw.get("thread_id")
        try:
            thread_id = int(thread_id) if thread_id is not None else None
        except (TypeError, ValueError):
            thread_id = None

        valid_ids = {int(c["thread_id"]) for c in candidates if c.get("thread_id") is not None}
        if thread_id is not None and thread_id not in valid_ids:
            logger.warning("Identity agent returned thread_id %s not in candidates", thread_id)
            return IdentityMatch(None, 0.0, "Model proposed a thread that was not offered.")

        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0

        return IdentityMatch(
            thread_id=thread_id,
            confidence=confidence,
            reasoning=str(raw.get("reasoning", "")).strip(),
        )

    @staticmethod
    def _resolve_by_domain(
        from_address: str, candidates: list[dict[str, Any]]
    ) -> IdentityMatch:
        """Fallback: match the sender's domain against exactly one supplier."""
        domain = from_address.rpartition("@")[2].lower()
        if not domain:
            return IdentityMatch(None, 0.0, "Sender address had no domain.")

        matches = [
            c
            for c in candidates
            if str(c.get("supplier_domain", "")).lower() == domain
        ]
        if len(matches) == 1:
            return IdentityMatch(
                thread_id=int(matches[0]["thread_id"]),
                confidence=0.8,
                reasoning=f"Sender domain {domain} uniquely matches this supplier.",
            )

        return IdentityMatch(
            None,
            0.0,
            f"Domain {domain} matched {len(matches)} open conversations - too ambiguous.",
        )
