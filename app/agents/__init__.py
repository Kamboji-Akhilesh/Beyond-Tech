"""AI agents. Each one degrades to a deterministic implementation when Gemini
is unavailable, so the workflow never stalls on a model outage."""

from app.agents.composer import Draft, EmailComposer
from app.agents.extractor import ExtractionResult, QuoteExtractor
from app.agents.identity import IdentityMatch, IdentityResolver
from app.agents.llm import LLMError, LLMGateway, get_gateway
from app.agents.negotiator import NegotiationDecision, NegotiationPlan, Negotiator

__all__ = [
    "Draft",
    "EmailComposer",
    "ExtractionResult",
    "IdentityMatch",
    "IdentityResolver",
    "LLMError",
    "LLMGateway",
    "NegotiationDecision",
    "NegotiationPlan",
    "Negotiator",
    "QuoteExtractor",
    "get_gateway",
]
