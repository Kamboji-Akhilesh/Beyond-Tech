"""MIME building and parsing, including text recovery from PDF attachments."""

from __future__ import annotations

import datetime as dt
import io
import logging
import mimetypes
from email import policy
from email.message import EmailMessage as PyEmailMessage
from email.parser import BytesParser
from email.utils import formatdate, getaddresses, make_msgid, parseaddr

from app.mail.models import Attachment, InboundEmail, OutboundEmail

logger = logging.getLogger(__name__)

MAX_EXTRACTED_CHARS = 20_000


def build_mime(email: OutboundEmail) -> tuple[str, bytes]:
    """Render an OutboundEmail to (message_id, raw RFC-822 bytes)."""
    message = PyEmailMessage()
    message_id = email.message_id or make_msgid(domain="acme-textiles.example")

    display_from = (
        f"{email.from_name} <{email.from_address}>" if email.from_name else email.from_address
    )
    message["From"] = display_from
    message["To"] = email.to_address
    message["Subject"] = email.subject
    message["Message-ID"] = message_id
    message["Date"] = formatdate(localtime=False)

    if email.in_reply_to:
        message["In-Reply-To"] = email.in_reply_to
    references = list(email.references)
    if email.in_reply_to and email.in_reply_to not in references:
        references.append(email.in_reply_to)
    if references:
        message["References"] = " ".join(references)

    message.set_content(email.body)

    for attachment in email.attachments:
        maintype, _, subtype = attachment.content_type.partition("/")
        message.add_attachment(
            attachment.content,
            maintype=maintype or "application",
            subtype=subtype or "octet-stream",
            filename=attachment.filename,
        )

    return message_id, message.as_bytes()


def parse_mime(raw: bytes, source_ref: str | None = None) -> InboundEmail:
    """Parse raw RFC-822 bytes into an InboundEmail, extracting attachment text."""
    parsed = BytesParser(policy=policy.default).parsebytes(raw)

    _, from_address = parseaddr(parsed.get("From", ""))
    _, to_address = parseaddr(parsed.get("To", ""))

    references_header = parsed.get("References", "") or ""
    references = [ref for ref, _ in _split_message_ids(references_header)]

    body = _extract_body(parsed)
    attachments = _extract_attachments(parsed)

    return InboundEmail(
        message_id=(parsed.get("Message-ID") or "").strip(),
        from_address=(from_address or "").strip().lower(),
        to_address=(to_address or "").strip().lower(),
        subject=parsed.get("Subject", "") or "",
        body=body,
        in_reply_to=(parsed.get("In-Reply-To") or "").strip() or None,
        references=references,
        attachments=attachments,
        received_at=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None),
        source_ref=source_ref,
    )


def _split_message_ids(header: str) -> list[tuple[str, str]]:
    """Split a References header into individual message-ids."""
    tokens = header.replace("\n", " ").replace("\r", " ").split()
    return [(token, token) for token in tokens if token.startswith("<")]


def _extract_body(parsed: PyEmailMessage) -> str:
    """Prefer text/plain; fall back to a crude de-tag of text/html."""
    if parsed.is_multipart():
        plain = parsed.get_body(preferencelist=("plain",))
        if plain is not None:
            return _decode_part(plain)
        html = parsed.get_body(preferencelist=("html",))
        if html is not None:
            return _strip_html(_decode_part(html))
        return ""

    content = _decode_part(parsed)
    if parsed.get_content_type() == "text/html":
        return _strip_html(content)
    return content


def _decode_part(part) -> str:
    try:
        payload = part.get_content()
    except (LookupError, ValueError):  # unknown charset
        raw = part.get_payload(decode=True) or b""
        payload = raw.decode("utf-8", errors="replace")
    return payload if isinstance(payload, str) else str(payload)


def _strip_html(html: str) -> str:
    import re

    text = re.sub(r"<br\s*/?>", "\n", html, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", "\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _extract_attachments(parsed: PyEmailMessage) -> list[Attachment]:
    attachments: list[Attachment] = []
    if not parsed.is_multipart():
        return attachments

    for part in parsed.iter_attachments():
        filename = part.get_filename() or "attachment"
        content_type = part.get_content_type()
        content = part.get_payload(decode=True) or b""
        attachment = Attachment(
            filename=filename, content_type=content_type, content=content
        )
        attachment.extracted_text = extract_attachment_text(attachment)
        attachments.append(attachment)

    return attachments


def extract_attachment_text(attachment: Attachment) -> str | None:
    """Recover text from an attachment so the LLM can read PDF quotations.

    Returns None for formats we cannot read (images, spreadsheets); those are
    surfaced to the extraction agent as a note rather than silently dropped.
    """
    content_type = (attachment.content_type or "").lower()
    name = (attachment.filename or "").lower()

    if content_type == "application/pdf" or name.endswith(".pdf"):
        return _extract_pdf_text(attachment.content, attachment.filename)

    if content_type.startswith("text/") or name.endswith((".txt", ".csv", ".md")):
        return attachment.content.decode("utf-8", errors="replace")[:MAX_EXTRACTED_CHARS]

    logger.info(
        "No text extractor for attachment %s (%s); it will be flagged to the agent",
        attachment.filename,
        content_type,
    )
    return None


def _extract_pdf_text(content: bytes, filename: str) -> str | None:
    if not content:
        return None
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - dependency is in requirements.txt
        logger.warning("pypdf is not installed; cannot read PDF attachment %s", filename)
        return None

    try:
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # a malformed PDF must not kill the workflow
        logger.warning("Failed to read PDF attachment %s: %s", filename, exc)
        return None

    text = "\n".join(pages).strip()
    if not text:
        # Scanned/image-only PDF. Say so explicitly — the agent then asks the
        # supplier to resend rather than inventing numbers.
        return "[PDF contained no extractable text layer - likely a scanned image]"
    return text[:MAX_EXTRACTED_CHARS]


def guess_content_type(filename: str) -> str:
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def addresses_in_header(header: str) -> list[str]:
    return [addr.lower() for _, addr in getaddresses([header]) if addr]
