"""Enumerations for procurement, supplier-thread and workflow-task state."""

from __future__ import annotations

from enum import Enum


class ProcurementState(str, Enum):
    """Lifecycle of a single procurement request.

    Transitions are driven exclusively by the workflow engine; the API only
    creates requests and reads state.
    """

    DRAFT = "draft"
    SUPPLIERS_MATCHED = "suppliers_matched"
    RFQ_SENT = "rfq_sent"
    COLLECTING_QUOTES = "collecting_quotes"
    NEGOTIATING = "negotiating"
    EVALUATING = "evaluating"
    AWARDED = "awarded"
    PO_SENT = "po_sent"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL_PROCUREMENT_STATES


_TERMINAL_PROCUREMENT_STATES = frozenset(
    {ProcurementState.COMPLETED, ProcurementState.FAILED, ProcurementState.CANCELLED}
)


class ThreadState(str, Enum):
    """Per-supplier conversation state within one procurement."""

    PENDING = "pending"              # created, RFQ not yet dispatched
    RFQ_SENT = "rfq_sent"
    AWAITING_REPLY = "awaiting_reply"
    REMINDED = "reminded"
    QUOTED = "quoted"
    CLARIFYING = "clarifying"        # supplier asked us a question
    NEGOTIATING = "negotiating"
    DECLINED = "declined"            # supplier explicitly said no
    NO_RESPONSE = "no_response"      # deadline passed with silence
    AWARDED = "awarded"
    PO_CONFIRMED = "po_confirmed"
    PO_REJECTED = "po_rejected"
    NOT_SELECTED = "not_selected"


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"     # will be retried
    DEAD = "dead"         # retries exhausted; needs human attention
    CANCELLED = "cancelled"


class TaskKind(str, Enum):
    MATCH_SUPPLIERS = "match_suppliers"
    SEND_RFQ = "send_rfq"
    SUPPLIER_REMINDER = "supplier_reminder"
    RFQ_DEADLINE = "rfq_deadline"
    PROCESS_INBOUND = "process_inbound"
    EVALUATE_QUOTES = "evaluate_quotes"
    SEND_NEGOTIATION = "send_negotiation"
    AWARD_AND_SEND_PO = "award_and_send_po"
    PO_DEADLINE = "po_deadline"
    NOTIFY_UNSUCCESSFUL = "notify_unsuccessful"


class MessageDirection(str, Enum):
    OUTBOUND = "outbound"
    INBOUND = "inbound"


class ReplyIntent(str, Enum):
    """What a supplier's inbound email is trying to do."""

    QUOTE = "quote"
    REVISED_QUOTE = "revised_quote"
    CLARIFICATION_QUESTION = "clarification_question"
    DECLINE = "decline"
    PO_CONFIRMATION = "po_confirmation"
    PO_REJECTION = "po_rejection"
    ACKNOWLEDGEMENT = "acknowledgement"
    UNKNOWN = "unknown"
