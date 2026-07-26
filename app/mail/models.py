"""Transport-agnostic email value objects.

The workflow only ever deals in these; whether the bytes travelled over real
SMTP/IMAP or through the file-backed mock mailbox is the adapter's problem.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Attachment:
    filename: str
    content_type: str
    content: bytes = b""
    # Populated for PDFs/text by `app.mail.mime.extract_attachment_text`.
    extracted_text: str | None = None

    def summary(self) -> dict[str, Any]:
        """Serialisable form stored on EmailMessage.attachments (no raw bytes)."""
        return {
            "filename": self.filename,
            "content_type": self.content_type,
            "size_bytes": len(self.content),
            "extracted_text": self.extracted_text,
        }


@dataclass(slots=True)
class OutboundEmail:
    to_address: str
    subject: str
    body: str
    from_address: str
    from_name: str = ""
    in_reply_to: str | None = None
    references: list[str] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    # Assigned by the MIME builder if not supplied.
    message_id: str | None = None


@dataclass(slots=True)
class InboundEmail:
    message_id: str
    from_address: str
    to_address: str
    subject: str
    body: str
    in_reply_to: str | None = None
    references: list[str] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    received_at: dt.datetime | None = None
    # Adapter-specific handle (file path, IMAP UID) used to mark as consumed.
    source_ref: str | None = None

    def combined_text(self) -> str:
        """Body plus any text recovered from attachments, for the parsing agent."""
        parts = [self.body.strip()]
        for attachment in self.attachments:
            if attachment.extracted_text:
                parts.append(
                    f"\n\n--- attachment: {attachment.filename} ---\n"
                    f"{attachment.extracted_text.strip()}"
                )
        return "\n".join(p for p in parts if p)
