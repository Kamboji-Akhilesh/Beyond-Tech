"""Outbound email transports.

`MailboxTransport` writes .eml files to a local maildir-ish folder so the whole
workflow can be demonstrated with no credentials. `SMTPTransport` speaks real
SMTP (Gmail, Outlook, any relay). Both produce identical MIME bytes, so
switching `EMAIL_MODE` changes nothing above this layer.
"""

from __future__ import annotations

import itertools
import logging
import smtplib
import ssl
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

from app.mail.mime import build_mime
from app.mail.models import OutboundEmail
from app.settings import Settings

logger = logging.getLogger(__name__)


class TransportError(RuntimeError):
    """Raised on a send failure. The workflow engine treats this as retryable."""


class EmailTransport(ABC):
    @abstractmethod
    def send(self, email: OutboundEmail) -> str:
        """Send the email and return the RFC-822 Message-ID that was used."""

    def close(self) -> None:  # pragma: no cover - default no-op
        return None


class MailboxTransport(EmailTransport):
    """File-backed transport: drops .eml files into `<mailbox>/to_suppliers/`."""

    # Windows' time_ns() resolution is coarse enough that two sends in the same
    # tick collide, and a re-sent reservation deliberately reuses its
    # Message-ID, so neither is unique on its own.
    _counter = itertools.count()
    _lock = threading.Lock()

    def __init__(self, root: Path) -> None:
        self.outbox = root / "to_suppliers"
        self.outbox.mkdir(parents=True, exist_ok=True)
        (root / "to_suppliers" / "_delivered").mkdir(parents=True, exist_ok=True)

    def send(self, email: OutboundEmail) -> str:
        message_id, raw = build_mime(email)

        safe_id = "".join(c for c in message_id if c.isalnum() or c in "-_.")[:50]
        with self._lock:
            sequence = next(self._counter)
        filename = f"{time.time_ns()}-{sequence:06d}-{safe_id}.eml"
        path = self.outbox / filename

        # Write-then-rename so a reader never sees a half-written file.
        temp_path = path.with_suffix(".eml.part")
        temp_path.write_bytes(raw)
        temp_path.rename(path)

        logger.info("Delivered to mock mailbox: %s -> %s", email.to_address, path.name)
        return message_id


class SMTPTransport(EmailTransport):
    """Real SMTP transport. Connects per send — simple and robust for a PoC."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def send(self, email: OutboundEmail) -> str:
        message_id, raw = build_mime(email)
        s = self.settings

        try:
            if s.smtp_port == 465:
                client = smtplib.SMTP_SSL(
                    s.smtp_host, s.smtp_port, timeout=30, context=ssl.create_default_context()
                )
            else:
                client = smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=30)

            with client:
                client.ehlo()
                if s.smtp_starttls and s.smtp_port != 465:
                    client.starttls(context=ssl.create_default_context())
                    client.ehlo()
                if s.smtp_username:
                    client.login(s.smtp_username, s.smtp_password)
                client.sendmail(email.from_address, [email.to_address], raw)
        except (smtplib.SMTPException, OSError) as exc:
            raise TransportError(f"SMTP send to {email.to_address} failed: {exc}") from exc

        logger.info("Sent via SMTP to %s (%s)", email.to_address, message_id)
        return message_id


def build_transport(settings: Settings) -> EmailTransport:
    if settings.email_mode.lower() == "smtp":
        return SMTPTransport(settings)
    return MailboxTransport(settings.mailbox_path)
