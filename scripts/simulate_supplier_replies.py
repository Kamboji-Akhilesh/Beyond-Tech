"""Supplier simulator.

Plays the role of twelve cotton suppliers replying to the agent's email. It
watches the mock mailbox for outbound mail, decides what that supplier would do,
and drops a reply back into the inbox folder.

Each persona is chosen to exercise one of the awkward real-world cases:

    SUP-001  straightforward, competitive quote
    SUP-002  quotes a PARTIAL quantity only
    SUP-003  sends the quotation as a PDF attachment
    SUP-004  asks a CLARIFICATION QUESTION first, quotes after we answer
    SUP-005  NEVER REPLIES (exercises reminder + deadline handling)
    SUP-006  replies from a DIFFERENT ADDRESS (thread token still present)
    SUP-007  replies from a different address with a FRESH SUBJECT, quoting the
             reference only in the body (exercises identity resolution)
    SUP-008  DECLINES to quote
    SUP-009  RAISES ITS PRICE after negotiation
    SUP-010  DUPLICATE DELIVERY - sends the same reply twice
    SUP-011  quotes but its MOQ makes it ineligible
    SUP-012  inactive, never contacted

Usage:
    python scripts/simulate_supplier_replies.py --watch     # run alongside the API
    python scripts/simulate_supplier_replies.py --once      # single pass
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.mail.mime import parse_mime  # noqa: E402
from app.settings import get_settings  # noqa: E402
from scripts.minipdf import text_pdf  # noqa: E402

BUYER = "procurement@acme-textiles.example"


# ---------------------------------------------------------------------------
# personas
# ---------------------------------------------------------------------------


@dataclass
class Persona:
    code: str
    name: str
    contact: str
    email: str
    base_price: float
    lead_time_days: int
    payment_terms: str
    moq_tonnes: float
    offered_quantity: float | None = None      # None -> whatever was requested
    style: str = "plain"                       # plain|pdf|question_first|silent|decline|duplicate
    reply_from: str | None = None              # replies arrive from this address instead
    drop_thread_token: bool = False            # simulates a fresh compose window
    concession_pct: float = 4.0                # discount offered when we negotiate
    raise_price_on_negotiation: bool = False   # price goes UP after negotiation
    confirms_po: bool = True
    grades: list[str] = field(default_factory=lambda: ["Shankar-6"])


PERSONAS: dict[str, Persona] = {
    p.email: p
    for p in [
        Persona("SUP-001", "Gujarat Cotton Mills Ltd", "Rakesh Mehta",
                "sales@gujaratcotton.example", 1_845.0, 21, "Net 45", 25,
                concession_pct=6.0),
        Persona("SUP-002", "Nile Delta Fibres SAE", "Amira Hassan",
                "quotes@niledeltafibres.example", 1_790.0, 28, "Net 30", 20,
                offered_quantity=55.0, concession_pct=3.0),
        Persona("SUP-003", "West Texas Cotton Co-op", "Dale Brennan",
                "orders@wtxcottoncoop.example", 1_910.0, 35, "Net 30", 50,
                style="pdf", concession_pct=5.0),
        Persona("SUP-004", "Anatolia Pamuk Ticaret AS", "Emre Yilmaz",
                "export@anatoliapamuk.example", 1_868.0, 24,
                "30% advance, 70% against documents", 10,
                style="question_first", concession_pct=4.5),
        Persona("SUP-005", "Sahel Cotton Exporters SARL", "Ibrahim Toure",
                "info@sahelcotton.example", 1_700.0, 45, "Letter of credit at sight", 15,
                style="silent"),
        Persona("SUP-006", "Queensland Fibre Traders Pty", "Sarah Whitlock",
                "trade@qldfibre.example", 1_925.0, 40, "Net 60", 30,
                reply_from="s.whitlock@qldfibre.example", concession_pct=2.0),
        Persona("SUP-007", "Tashkent Cotton Union", "Dilnoza Karimova",
                "sales@tashkentcotton.example", 1_880.0, 33, "Net 30", 40,
                reply_from="d.karimova@tashkentcotton.example",
                drop_thread_token=True, concession_pct=3.5),
        Persona("SUP-008", "Sao Paulo Algodao Ltda", "Beatriz Almeida",
                "comercial@spalgodao.example", 1_950.0, 38, "Net 45", 35,
                style="decline"),
        Persona("SUP-009", "Karachi Textile Supply Pvt", "Faisal Qureshi",
                "export@karachitextile.example", 1_815.0, 26, "Net 15", 20,
                raise_price_on_negotiation=True),
        Persona("SUP-010", "Hellenic Cotton Exports SA", "Nikos Papadakis",
                "sales@helleniccotton.example", 1_899.0, 30, "Net 30", 25,
                style="duplicate", concession_pct=4.0),
        Persona("SUP-011", "Bulk Bale Consolidated Inc", "Marcus Reed",
                "bulk@bulkbale.example", 1_640.0, 20, "Net 30", 500),
    ]
}


# ---------------------------------------------------------------------------
# simulator
# ---------------------------------------------------------------------------


class SupplierSimulator:
    def __init__(self, mailbox: Path, seed: int | None = None) -> None:
        self.outbox = mailbox / "to_suppliers"          # mail FROM the agent
        self.delivered = self.outbox / "_delivered"
        self.inbox = mailbox / "to_buyer"               # mail TO the agent
        self.state_file = mailbox / "_simulator_state.json"

        for directory in (self.outbox, self.delivered, self.inbox):
            directory.mkdir(parents=True, exist_ok=True)

        self.rng = random.Random(seed)
        self.state: dict[str, dict] = self._load_state()
        # Windows' time_ns() resolution is coarse enough that two sends in the
        # same tick collide; a counter keeps filenames unique.
        self._seq = 0

    # -- persistence --------------------------------------------------------

    def _load_state(self) -> dict[str, dict]:
        if self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {}

    def _save_state(self) -> None:
        self.state_file.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def _supplier_state(self, email: str) -> dict:
        return self.state.setdefault(email, {"asked_question": False, "current_price": None})

    # -- main loop ----------------------------------------------------------

    def run_once(self) -> int:
        handled = 0
        for path in sorted(self.outbox.glob("*.eml")):
            try:
                message = parse_mime(path.read_bytes(), source_ref=str(path))
            except Exception as exc:
                print(f"  ! could not parse {path.name}: {exc}")
                path.rename(self.delivered / path.name)
                continue

            try:
                self._handle(message)
                handled += 1
            finally:
                path.rename(self.delivered / path.name)

        if handled:
            self._save_state()
        return handled

    def watch(self, interval: float = 1.0) -> None:
        print(f"Supplier simulator watching {self.outbox} (Ctrl-C to stop)\n")
        try:
            while True:
                self.run_once()
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nSimulator stopped.")

    # -- dispatch -----------------------------------------------------------

    def _handle(self, message) -> None:
        recipient = message.to_address.lower()
        persona = PERSONAS.get(recipient)
        if persona is None:
            print(f"  - no persona for {recipient}; ignoring")
            return

        subject = message.subject
        kind = self._classify(subject)
        print(f"  > {persona.code} received [{kind}] {subject[:70]}")

        if persona.style == "silent":
            print(f"    {persona.code} stays silent (never replies)")
            return

        handler = {
            "rfq": self._reply_to_rfq,
            "reminder": self._reply_to_reminder,
            "negotiation": self._reply_to_negotiation,
            "missing_details": self._reply_with_missing_details,
            "clarification": self._reply_after_clarification,
            "purchase_order": self._reply_to_po,
            "regret": lambda *_: None,
        }.get(kind)

        if handler is None:
            print(f"    (no scripted behaviour for '{kind}')")
            return

        handler(persona, message)

    @staticmethod
    def _classify(subject: str) -> str:
        lowered = subject.lower()
        if "purchase order" in lowered:
            return "purchase_order"
        if "commercial review" in lowered:
            return "negotiation"
        if "additional detail needed" in lowered:
            return "missing_details"
        if "clarification" in lowered:
            return "clarification"
        if lowered.startswith("reminder") or "reminder:" in lowered:
            return "reminder"
        if "request for quotation" in lowered:
            return "rfq"
        if "outcome" in lowered:
            return "regret"
        return "unknown"

    # -- behaviours ---------------------------------------------------------

    def _reply_to_rfq(self, persona: Persona, message) -> None:
        state = self._supplier_state(persona.email)

        if persona.style == "decline":
            self._send(
                persona,
                message,
                body=(
                    f"Dear Procurement team,\n\n"
                    f"Thank you for the enquiry. Regrettably our entire crop for this "
                    f"season is already committed and we are unable to supply against "
                    f"this requirement.\n\n"
                    f"We would welcome the opportunity to quote next season.\n\n"
                    f"Best regards,\n{persona.contact}\n{persona.name}"
                ),
            )
            return

        if persona.style == "question_first" and not state["asked_question"]:
            state["asked_question"] = True
            self._send(
                persona,
                message,
                body=(
                    f"Dear Procurement team,\n\n"
                    f"Thank you for the enquiry. Before we price this, could you confirm "
                    f"the delivery Incoterm and the destination port? Our pricing differs "
                    f"materially between FOB and CIF.\n\n"
                    f"We will send our quotation as soon as you confirm.\n\n"
                    f"Best regards,\n{persona.contact}\n{persona.name}"
                ),
            )
            return

        self._send_quote(persona, message)

    def _reply_to_reminder(self, persona: Persona, message) -> None:
        state = self._supplier_state(persona.email)
        if state.get("current_price") is not None:
            print(f"    {persona.code} already quoted; ignoring reminder")
            return
        self._send_quote(persona, message)

    def _reply_after_clarification(self, persona: Persona, message) -> None:
        self._send_quote(persona, message)

    def _reply_with_missing_details(self, persona: Persona, message) -> None:
        state = self._supplier_state(persona.email)
        price = state.get("current_price") or persona.base_price
        quantity = persona.offered_quantity or self._requested_quantity(message) or 100
        self._send(
            persona,
            message,
            body=(
                f"Dear Procurement team,\n\n"
                f"Apologies for the omission. To complete our offer:\n\n"
                f"- Price: USD {price:,.2f} per tonne\n"
                f"- Quantity available: {quantity:g} MT\n"
                f"- Lead time: {persona.lead_time_days} days from order confirmation\n"
                f"- Payment terms: {persona.payment_terms}\n"
                f"- Minimum order quantity: {persona.moq_tonnes:g} MT\n\n"
                f"Best regards,\n{persona.contact}\n{persona.name}"
            ),
        )

    def _reply_to_negotiation(self, persona: Persona, message) -> None:
        state = self._supplier_state(persona.email)
        current = state.get("current_price") or persona.base_price

        if persona.raise_price_on_negotiation:
            # Freight/FX moved against them between rounds - a real and annoying case.
            new_price = round(current * 1.035, 2)
            state["current_price"] = new_price
            self._send(
                persona,
                message,
                body=(
                    f"Dear Procurement team,\n\n"
                    f"Thank you for coming back to us. Unfortunately we are unable to "
                    f"improve on our earlier number. Freight rates on this lane have "
                    f"risen since we quoted and our revised price is USD "
                    f"{new_price:,.2f} per tonne for "
                    f"{persona.offered_quantity or self._requested_quantity(message) or 100:g} MT.\n\n"
                    f"Lead time remains {persona.lead_time_days} days and payment terms "
                    f"{persona.payment_terms}. This price is firm for 5 working days.\n\n"
                    f"Best regards,\n{persona.contact}\n{persona.name}"
                ),
            )
            return

        new_price = round(current * (1 - persona.concession_pct / 100), 2)
        state["current_price"] = new_price
        quantity = persona.offered_quantity or self._requested_quantity(message) or 100

        self._send(
            persona,
            message,
            body=(
                f"Dear Procurement team,\n\n"
                f"Thank you for the feedback on our quotation. We have reviewed our "
                f"costing and can offer a revised price of USD {new_price:,.2f} per tonne "
                f"for {quantity:g} MT.\n\n"
                f"Lead time stays at {persona.lead_time_days} days and payment terms "
                f"remain {persona.payment_terms}. This is our best and final offer for "
                f"this volume.\n\n"
                f"Best regards,\n{persona.contact}\n{persona.name}"
            ),
        )

    def _reply_to_po(self, persona: Persona, message) -> None:
        if not persona.confirms_po:
            print(f"    {persona.code} does not confirm the purchase order")
            return

        po_number = self._extract(r"(PO-[A-Z0-9\-]+)", message.subject) or "the purchase order"
        self._send(
            persona,
            message,
            body=(
                f"Dear Procurement team,\n\n"
                f"We confirm acceptance of {po_number}. The order is booked and we will "
                f"share the shipping schedule shortly. Your PO number will appear on all "
                f"invoices and documents.\n\n"
                f"Thank you for the business.\n\n"
                f"Best regards,\n{persona.contact}\n{persona.name}"
            ),
        )

    # -- quote construction -------------------------------------------------

    def _send_quote(self, persona: Persona, message) -> None:
        state = self._supplier_state(persona.email)
        requested = self._requested_quantity(message) or 100.0
        quantity = persona.offered_quantity or requested

        # Small deterministic-per-run jitter so runs are not identical.
        price = round(persona.base_price * self.rng.uniform(0.985, 1.015), 2)
        state["current_price"] = price

        partial_note = ""
        if quantity < requested:
            partial_note = (
                f"\nPlease note we can only cover {quantity:g} MT of the {requested:g} MT "
                f"requested; the balance would need to come from another source.\n"
            )

        if persona.style == "pdf":
            pdf = text_pdf(
                [
                    f"{persona.name}",
                    "QUOTATION",
                    "",
                    f"Reference: {self._extract(r'(PR-[0-9]{4}-[A-Z0-9]+)', message.subject) or 'RFQ'}",
                    f"Grade: {persona.grades[0]}",
                    "",
                    f"Unit price: USD {price:,.2f} per metric tonne",
                    f"Quantity available: {quantity:g} MT",
                    f"Lead time: {persona.lead_time_days} days ex works",
                    f"Payment terms: {persona.payment_terms}",
                    f"Minimum order quantity: {persona.moq_tonnes:g} MT",
                    "",
                    "Validity: 10 working days from the date of this quotation.",
                    "",
                    f"For and on behalf of {persona.name}",
                    persona.contact,
                ]
            )
            self._send(
                persona,
                message,
                body=(
                    f"Dear Procurement team,\n\n"
                    f"Please find our formal quotation attached as a PDF.\n"
                    f"{partial_note}\n"
                    f"Best regards,\n{persona.contact}\n{persona.name}"
                ),
                attachment=("quotation.pdf", "application/pdf", pdf),
            )
            return

        body = (
            f"Dear Procurement team,\n\n"
            f"Thank you for your enquiry. We are pleased to quote as follows:\n\n"
            f"  Grade                : {persona.grades[0]}\n"
            f"  Price                : USD {price:,.2f} per metric tonne\n"
            f"  Quantity available   : {quantity:g} MT\n"
            f"  Lead time            : {persona.lead_time_days} days from order confirmation\n"
            f"  Payment terms        : {persona.payment_terms}\n"
            f"  Minimum order qty    : {persona.moq_tonnes:g} MT\n"
            f"  Validity             : 10 working days\n"
            f"{partial_note}\n"
            f"We look forward to your order.\n\n"
            f"Best regards,\n{persona.contact}\n{persona.name}"
        )
        self._send(persona, message, body=body)

        if persona.style == "duplicate":
            # Mail server retry: the exact same message, delivered twice.
            print(f"    {persona.code} reply is delivered twice (duplicate test)")
            self._send(persona, message, body=body, reuse_last_message_id=True)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _extract(pattern: str, text: str) -> str | None:
        match = re.search(pattern, text or "")
        return match.group(1) if match else None

    @staticmethod
    def _requested_quantity(message) -> float | None:
        match = re.search(r"([\d,]+(?:\.\d+)?)\s*tonnes", message.subject or "", re.IGNORECASE)
        if not match:
            match = re.search(r"([\d,]+(?:\.\d+)?)\s*tonnes", message.body or "", re.IGNORECASE)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                return None
        return None

    _last_message_id: str | None = None

    def _send(
        self,
        persona: Persona,
        original,
        *,
        body: str,
        attachment: tuple[str, str, bytes] | None = None,
        reuse_last_message_id: bool = False,
    ) -> None:
        subject = original.subject or ""
        if persona.drop_thread_token:
            # Fresh compose window: no [ACME-RFQ-xxxx] tag, no Re:, and the
            # reference only mentioned in prose.
            reference = self._extract(r"(PR-[0-9]{4}-[A-Z0-9]+)", subject) or "your enquiry"
            subject = f"Cotton offer from {persona.name}"
            body = f"(Regarding your enquiry {reference}.)\n\n{body}"
        elif not subject.lower().startswith("re:"):
            subject = f"Re: {subject}"

        sender = persona.reply_from or persona.email

        reply = EmailMessage()
        reply["From"] = f"{persona.contact} <{sender}>"
        reply["To"] = BUYER
        reply["Subject"] = subject
        reply["Date"] = formatdate(localtime=False)

        if reuse_last_message_id and self._last_message_id:
            message_id = self._last_message_id
        else:
            message_id = make_msgid(domain=sender.rpartition("@")[2])
            self._last_message_id = message_id
        reply["Message-ID"] = message_id

        if not persona.drop_thread_token and original.message_id:
            reply["In-Reply-To"] = original.message_id
            reply["References"] = original.message_id

        reply.set_content(body)

        if attachment:
            filename, content_type, data = attachment
            maintype, _, subtype = content_type.partition("/")
            reply.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)

        self._seq += 1
        path = self.inbox / f"{time.time_ns()}-{self._seq:04d}-{persona.code}.eml"
        temp = path.with_suffix(".eml.part")
        temp.write_bytes(reply.as_bytes())
        temp.rename(path)

        marker = f" from {sender}" if sender != persona.email else ""
        print(f"    < {persona.code} replied{marker}: {subject[:60]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate supplier email replies")
    parser.add_argument("--watch", action="store_true", help="Poll continuously")
    parser.add_argument("--once", action="store_true", help="Process pending mail and exit")
    parser.add_argument("--interval", type=float, default=1.0, help="Poll interval in seconds")
    parser.add_argument("--seed", type=int, default=None, help="Seed for price jitter")
    args = parser.parse_args()

    settings = get_settings()
    simulator = SupplierSimulator(settings.mailbox_path, seed=args.seed)

    if args.once or not args.watch:
        count = simulator.run_once()
        print(f"Processed {count} outbound message(s).")
    else:
        simulator.watch(args.interval)


if __name__ == "__main__":
    main()
