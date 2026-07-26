"""Reply parsing.

These run against the deterministic fallback extractor (no API key in tests),
which is exactly the path that must keep working during a model outage. The
grounding check is tested directly since it guards the LLM path.
"""

from __future__ import annotations

from app.agents.extractor import ExtractionResult, QuoteExtractor
from app.agents.llm import LLMGateway
from app.domain.enums import ReplyIntent
from app.mail.threading import extract_token, format_subject, strip_quoted_reply


def make_extractor(settings) -> QuoteExtractor:
    return QuoteExtractor(LLMGateway(settings))


QUOTE_EMAIL = """Dear Procurement team,

Thank you for your enquiry. We are pleased to quote as follows:

  Grade                : Shankar-6
  Price                : USD 1,845.00 per metric tonne
  Quantity available   : 100 MT
  Lead time            : 21 days from order confirmation
  Payment terms        : Net 45
  Minimum order qty    : 25 MT

Best regards,
Rakesh Mehta
"""


class TestRuleBasedExtraction:
    def test_reads_a_standard_quote(self, settings):
        result = make_extractor(settings).extract(
            email_text=QUOTE_EMAIL,
            subject="Re: Request for Quotation",
            requested_quantity=100,
            requested_grade="Shankar-6",
            currency="USD",
        )
        assert result.intent is ReplyIntent.QUOTE
        assert result.price_per_tonne == 1845.0
        assert result.quantity_tonnes == 100.0
        assert result.lead_time_days == 21
        assert result.payment_terms.lower().startswith("net 45")
        assert result.moq_tonnes == 25.0
        assert result.extracted_by == "rules"

    def test_detects_partial_availability(self, settings):
        text = QUOTE_EMAIL.replace("Quantity available   : 100 MT", "Quantity available   : 55 MT")
        result = make_extractor(settings).extract(
            email_text=text,
            subject="Re: RFQ",
            requested_quantity=100,
            requested_grade=None,
            currency="USD",
        )
        assert result.quantity_tonnes == 55.0
        assert result.quantity_tonnes < 100

    def test_detects_a_decline(self, settings):
        result = make_extractor(settings).extract(
            email_text="We regret that we are unable to supply against this requirement.",
            subject="Re: RFQ",
            requested_quantity=100,
            requested_grade=None,
            currency="USD",
        )
        assert result.intent is ReplyIntent.DECLINE

    def test_detects_a_clarification_question(self, settings):
        result = make_extractor(settings).extract(
            email_text="Could you confirm the delivery Incoterm and destination port?",
            subject="Re: RFQ",
            requested_quantity=100,
            requested_grade=None,
            currency="USD",
        )
        assert result.intent is ReplyIntent.CLARIFICATION_QUESTION
        assert result.clarification_question

    def test_detects_a_po_confirmation(self, settings):
        result = make_extractor(settings).extract(
            email_text="We confirm acceptance of PO-PR-2026-1234-R0-01. The order is booked.",
            subject="Re: Purchase Order",
            requested_quantity=100,
            requested_grade=None,
            currency="USD",
        )
        assert result.intent is ReplyIntent.PO_CONFIRMATION

    def test_converts_weeks_to_days(self, settings):
        result = make_extractor(settings).extract(
            email_text="Price USD 1,800.00 per tonne for 100 MT. Delivery in 4 weeks.",
            subject="Re: RFQ",
            requested_quantity=100,
            requested_grade=None,
            currency="USD",
        )
        assert result.lead_time_days == 28

    def test_missing_fields_are_reported_not_invented(self, settings):
        result = make_extractor(settings).extract(
            email_text="We can offer USD 1,800.00 per tonne. Please advise if of interest.",
            subject="Re: RFQ",
            requested_quantity=100,
            requested_grade=None,
            currency="USD",
        )
        assert result.price_per_tonne == 1800.0
        assert result.quantity_tonnes is None
        assert "quantity_tonnes" in result.missing_fields
        assert "lead_time_days" in result.missing_fields


class TestGrounding:
    """A number the model returns must actually appear in the supplier's email."""

    def test_grounded_values_keep_their_confidence(self):
        result = ExtractionResult(
            intent=ReplyIntent.QUOTE,
            price_per_tonne=1845.0,
            quantity_tonnes=100.0,
            lead_time_days=21,
            confidence=0.95,
        )
        grounded = QuoteExtractor._ground(result, QUOTE_EMAIL)
        assert grounded.confidence == 0.95

    def test_hallucinated_price_lowers_confidence(self):
        """1,650 never appears in the email - the model carried it over."""
        result = ExtractionResult(
            intent=ReplyIntent.QUOTE,
            price_per_tonne=1650.0,
            quantity_tonnes=100.0,
            lead_time_days=21,
            confidence=0.95,
        )
        grounded = QuoteExtractor._ground(result, QUOTE_EMAIL)
        assert grounded.confidence <= 0.45
        assert "price_per_tonne" in grounded.notes

    def test_nulls_are_always_grounded(self):
        result = ExtractionResult(intent=ReplyIntent.QUOTE, confidence=0.9)
        assert QuoteExtractor._ground(result, "no numbers here").confidence == 0.9


class TestThreadingHelpers:
    def test_subject_round_trip(self):
        subject = format_subject("A1B2C3D4", "Request for Quotation - 100 tonnes")
        assert extract_token(subject) == "A1B2C3D4"

    def test_subject_is_not_double_tagged(self):
        once = format_subject("A1B2C3D4", "RFQ")
        assert format_subject("A1B2C3D4", once) == once

    def test_token_survives_a_reply_prefix(self):
        assert extract_token("Re: [ACME-RFQ-DEADBEEF] quotation") == "DEADBEEF"

    def test_token_is_found_in_the_body_too(self):
        assert extract_token(None, "as per [ACME-RFQ-01234567] please find") == "01234567"

    def test_no_token_returns_none(self):
        assert extract_token("Cotton offer from Tashkent") is None

    def test_quoted_history_is_stripped(self):
        body = (
            "Our revised price is USD 1,700.00 per tonne.\n\n"
            "On Mon, 3 Feb 2026 at 09:12, ACME Procurement wrote:\n"
            "> Could you review your price towards USD 1,650.00 per tonne?\n"
            "> Kind regards\n"
        )
        trimmed = strip_quoted_reply(body)
        assert "1,700.00" in trimmed
        assert "1,650.00" not in trimmed

    def test_original_message_marker_is_stripped(self):
        body = "New price 1750.\n-----Original Message-----\nOld price 1900."
        assert "1900" not in strip_quoted_reply(body)

    def test_unquoted_body_is_untouched(self):
        body = "Price USD 1,845.00 per tonne for 100 MT."
        assert strip_quoted_reply(body) == body
