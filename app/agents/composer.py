"""Email-composition agent.

Every outbound email has a deterministic template that already contains all the
commercially binding facts. Gemini is then asked to *rewrite that draft* for
tone and clarity — it never sources the numbers itself. If the rewrite fails or
drops a required fact, the template is sent instead.

The purchase order is template-only. A PO is a contractual document; there is no
upside to letting a model rephrase it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.agents.llm import LLMError, LLMGateway

logger = logging.getLogger(__name__)

_TONE_SYSTEM = """You are a procurement officer at ACME Textiles writing to cotton \
suppliers. Rewrite the draft email so it reads as clear, courteous business \
correspondence.

Hard rules:
- Keep every number, date, quantity, price, reference code and named term exactly as \
in the draft. Do not add, remove, or round any figure.
- Do not invent commitments, deadlines, or contact details that are not in the draft.
- Keep it under 200 words. Plain text only - no markdown, no bullet characters other \
than "-".
- End with the sign-off exactly as given in the draft.
- Return only the email body. No subject line, no commentary."""


@dataclass(slots=True)
class Draft:
    subject: str
    body: str


class EmailComposer:
    def __init__(self, gateway: LLMGateway, buyer_name: str) -> None:
        self.gateway = gateway
        self.buyer_name = buyer_name

    # -- public API ---------------------------------------------------------

    def rfq(
        self,
        *,
        supplier_name: str,
        reference: str,
        material: str,
        grade: str | None,
        quantity: float,
        currency: str,
        delivery_location: str,
        required_by: str | None,
        notes: str | None,
        response_deadline: str,
    ) -> Draft:
        grade_line = f"- Grade required: {grade}\n" if grade else ""
        required_line = f"- Required delivery by: {required_by}\n" if required_by else ""
        notes_line = f"\nAdditional notes: {notes}\n" if notes else ""

        body = (
            f"Dear {supplier_name},\n\n"
            f"ACME Textiles is sourcing {material.lower()} and would like to invite your "
            f"quotation under reference {reference}.\n\n"
            f"Requirement:\n"
            f"- Material: {material}\n"
            f"{grade_line}"
            f"- Quantity: {quantity:g} tonnes\n"
            f"- Delivery location: {delivery_location or 'to be confirmed'}\n"
            f"{required_line}"
            f"- Quoting currency: {currency}\n"
            f"{notes_line}\n"
            f"Please reply to this email by {response_deadline} with:\n"
            f"1. Price per tonne ({currency})\n"
            f"2. Quantity you can supply\n"
            f"3. Lead time in days\n"
            f"4. Payment terms\n"
            f"5. Your minimum order quantity\n\n"
            f"If you can supply only part of the quantity, please say so - partial "
            f"offers are welcome.\n\n"
            f"Kind regards,\n{self.buyer_name}"
        )

        subject = f"Request for Quotation - {quantity:g} tonnes {material} ({reference})"
        return self._polish(Draft(subject=subject, body=body), must_contain=[reference, f"{quantity:g}"])

    def reminder(self, *, supplier_name: str, reference: str, deadline: str) -> Draft:
        body = (
            f"Dear {supplier_name},\n\n"
            f"We have not yet received your quotation for {reference}. We are still keen "
            f"to include you in this evaluation.\n\n"
            f"Could you send your pricing by {deadline}? If you are unable to quote on "
            f"this occasion, a short reply saying so is equally helpful.\n\n"
            f"Kind regards,\n{self.buyer_name}"
        )
        return self._polish(Draft(subject=f"Reminder: quotation required ({reference})", body=body),
                            must_contain=[reference])

    def negotiation(
        self,
        *,
        supplier_name: str,
        reference: str,
        current_price: float,
        target_price: float,
        currency: str,
        quantity: float,
        rationale: str,
        deadline: str,
    ) -> Draft:
        body = (
            f"Dear {supplier_name},\n\n"
            f"Thank you for your quotation under {reference} at {currency} "
            f"{current_price:,.2f} per tonne for {quantity:g} tonnes.\n\n"
            f"{rationale}\n\n"
            f"Could you review your price towards {currency} {target_price:,.2f} per "
            f"tonne? If the unit price is fixed, we would also consider improved payment "
            f"terms or a shorter lead time.\n\n"
            f"Please confirm your best and final terms by {deadline}.\n\n"
            f"Kind regards,\n{self.buyer_name}"
        )
        return self._polish(
            Draft(subject=f"Re: quotation {reference} - commercial review", body=body),
            must_contain=[reference, f"{target_price:,.2f}"],
        )

    def clarification_answer(
        self,
        *,
        supplier_name: str,
        reference: str,
        question: str,
        answer: str,
        deadline: str,
    ) -> Draft:
        body = (
            f"Dear {supplier_name},\n\n"
            f"Thank you for your question regarding {reference}.\n\n"
            f"You asked: {question}\n\n"
            f"{answer}\n\n"
            f"With that clarified, please send your quotation by {deadline}.\n\n"
            f"Kind regards,\n{self.buyer_name}"
        )
        return Draft(subject=f"Re: {reference} - clarification", body=body)

    def missing_details_request(
        self, *, supplier_name: str, reference: str, missing: list[str], deadline: str
    ) -> Draft:
        pretty = {
            "price_per_tonne": "price per tonne",
            "quantity_tonnes": "quantity you can supply (tonnes)",
            "lead_time_days": "lead time in days",
            "payment_terms": "payment terms",
            "moq_tonnes": "minimum order quantity",
        }
        bullets = "\n".join(f"- {pretty.get(item, item)}" for item in missing)
        body = (
            f"Dear {supplier_name},\n\n"
            f"Thank you for responding to {reference}. Before we can evaluate your offer "
            f"we need a little more detail:\n\n{bullets}\n\n"
            f"Please send these by {deadline} and we will include your offer in the "
            f"evaluation.\n\n"
            f"Kind regards,\n{self.buyer_name}"
        )
        return Draft(subject=f"Re: {reference} - additional detail needed", body=body)

    def purchase_order(
        self,
        *,
        supplier_name: str,
        po_number: str,
        reference: str,
        material: str,
        grade: str | None,
        quantity: float,
        price_per_tonne: float,
        currency: str,
        total_value: float,
        lead_time_days: int | None,
        payment_terms: str | None,
        delivery_location: str,
        confirmation_deadline: str,
    ) -> Draft:
        """Deterministic only — the PO body is contractual and never LLM-rewritten."""
        lines = [
            f"Dear {supplier_name},",
            "",
            f"Following our evaluation of quotations under {reference}, we are pleased to "
            f"award you the following purchase order.",
            "",
            "=" * 58,
            f"PURCHASE ORDER {po_number}",
            "=" * 58,
            f"Buyer            : ACME Textiles",
            f"Supplier         : {supplier_name}",
            f"RFQ reference    : {reference}",
            f"Material         : {material}",
        ]
        if grade:
            lines.append(f"Grade            : {grade}")
        lines += [
            f"Quantity         : {quantity:g} tonnes",
            f"Unit price       : {currency} {price_per_tonne:,.2f} per tonne",
            f"Total value      : {currency} {total_value:,.2f}",
            f"Lead time        : {lead_time_days if lead_time_days is not None else 'as quoted'} days",
            f"Payment terms    : {payment_terms or 'as quoted'}",
            f"Delivery to      : {delivery_location or 'to be confirmed'}",
            "=" * 58,
            "",
            f"Please confirm acceptance of this purchase order by replying to this email "
            f"by {confirmation_deadline}. Quote {po_number} on all invoices and shipping "
            f"documents.",
            "",
            f"Kind regards,\n{self.buyer_name}",
        ]
        return Draft(
            subject=f"Purchase Order {po_number} - {quantity:g} tonnes {material} ({reference})",
            body="\n".join(lines),
        )

    def regret(self, *, supplier_name: str, reference: str) -> Draft:
        body = (
            f"Dear {supplier_name},\n\n"
            f"Thank you for quoting against {reference}. On this occasion we have placed "
            f"the order elsewhere, but we valued your response and will include you in "
            f"future enquiries.\n\n"
            f"Kind regards,\n{self.buyer_name}"
        )
        return Draft(subject=f"Re: {reference} - outcome", body=body)

    # -- internals ----------------------------------------------------------

    def _polish(self, draft: Draft, must_contain: list[str]) -> Draft:
        """Ask Gemini to improve the wording, then verify nothing was lost."""
        if not self.gateway.available:
            return draft

        try:
            rewritten = self.gateway.compose(
                system=_TONE_SYSTEM,
                user=f"Draft email to rewrite:\n\n{draft.body}",
                max_tokens=1200,
            )
        except LLMError as exc:
            logger.warning("Compose failed, sending the template as-is: %s", exc)
            return draft

        missing = [token for token in must_contain if token and token not in rewritten]
        if missing:
            logger.warning(
                "LLM rewrite dropped required tokens %s - falling back to template", missing
            )
            return draft

        if self.buyer_name not in rewritten:
            rewritten = f"{rewritten.rstrip()}\n\nKind regards,\n{self.buyer_name}"

        return Draft(subject=draft.subject, body=rewritten)
