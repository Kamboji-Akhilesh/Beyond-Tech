"""Inbound email sources.

`MailboxInbox` reads .eml files that the supplier simulator drops into
`<mailbox>/to_buyer/`; `IMAPInbox` reads UNSEEN mail from a real mailbox.

Neither adapter guarantees exactly-once delivery — an IMAP connection can drop
after fetch but before the \\Seen flag is stored, and the simulator can be
re-run. Deduplication is therefore the workflow's job (unique `rfc_message_id`
on `email_messages`), not the adapter's.
"""

from __future__ import annotations

import email.utils
import imaplib
import logging
from abc import ABC, abstractmethod
from pathlib import Path

from app.mail.mime import parse_mime
from app.mail.models import InboundEmail
from app.settings import Settings

logger = logging.getLogger(__name__)

MAX_FETCH_PER_POLL = 25


class InboxError(RuntimeError):
    """Raised on a fetch failure. The poller logs and retries on the next tick."""


class EmailInbox(ABC):
    @abstractmethod
    def fetch_new(self) -> list[InboundEmail]:
        """Return unread messages. Safe to return the same message twice."""

    @abstractmethod
    def mark_consumed(self, message: InboundEmail) -> None:
        """Best-effort 'do not hand me this again'."""

    def close(self) -> None:  # pragma: no cover - default no-op
        return None


class MailboxInbox(EmailInbox):
    def __init__(self, root: Path) -> None:
        self.inbox = root / "to_buyer"
        self.consumed = self.inbox / "_consumed"
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.consumed.mkdir(parents=True, exist_ok=True)

    def fetch_new(self) -> list[InboundEmail]:
        messages: list[InboundEmail] = []
        for path in sorted(self.inbox.glob("*.eml"))[:MAX_FETCH_PER_POLL]:
            try:
                raw = path.read_bytes()
            except OSError as exc:  # file still being written
                logger.debug("Skipping unreadable %s: %s", path.name, exc)
                continue
            try:
                messages.append(parse_mime(raw, source_ref=str(path)))
            except Exception as exc:
                logger.error("Could not parse %s, quarantining: %s", path.name, exc)
                self._quarantine(path)
        return messages

    def mark_consumed(self, message: InboundEmail) -> None:
        if not message.source_ref:
            return
        path = Path(message.source_ref)
        if path.exists():
            try:
                path.rename(self.consumed / path.name)
            except OSError as exc:  # pragma: no cover - concurrent consumer
                logger.debug("Could not archive %s: %s", path.name, exc)

    def _quarantine(self, path: Path) -> None:
        bad_dir = self.inbox / "_unparseable"
        bad_dir.mkdir(exist_ok=True)
        try:
            path.rename(bad_dir / path.name)
        except OSError:  # pragma: no cover
            pass


class IMAPInbox(EmailInbox):
    """Polls a real IMAP mailbox for UNSEEN messages."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def fetch_new(self) -> list[InboundEmail]:
        s = self.settings
        messages: list[InboundEmail] = []
        try:
            with imaplib.IMAP4_SSL(s.imap_host, s.imap_port) as client:
                client.login(s.imap_username, s.imap_password)
                client.select(s.imap_folder)

                status, data = client.search(None, "UNSEEN")
                if status != "OK":
                    raise InboxError(f"IMAP search failed: {status}")

                uids = data[0].split()[:MAX_FETCH_PER_POLL]
                for uid in uids:
                    status, payload = client.fetch(uid, "(BODY.PEEK[])")
                    if status != "OK" or not payload or not isinstance(payload[0], tuple):
                        logger.warning("IMAP fetch failed for uid %s", uid)
                        continue
                    raw = payload[0][1]
                    try:
                        messages.append(parse_mime(raw, source_ref=uid.decode()))
                    except Exception as exc:
                        logger.error("Could not parse IMAP uid %s: %s", uid, exc)
                        # Flag it read so a permanently broken message cannot
                        # wedge the poller on every tick.
                        client.store(uid, "+FLAGS", "\\Seen")
        except (imaplib.IMAP4.error, OSError) as exc:
            raise InboxError(f"IMAP poll failed: {exc}") from exc

        return messages

    def mark_consumed(self, message: InboundEmail) -> None:
        if not message.source_ref:
            return
        s = self.settings
        try:
            with imaplib.IMAP4_SSL(s.imap_host, s.imap_port) as client:
                client.login(s.imap_username, s.imap_password)
                client.select(s.imap_folder)
                client.store(message.source_ref.encode(), "+FLAGS", "\\Seen")
        except (imaplib.IMAP4.error, OSError) as exc:  # pragma: no cover - network
            # Not fatal: DB-level dedupe already prevents double processing.
            logger.warning("Could not flag IMAP message %s as seen: %s", message.source_ref, exc)


def build_inbox(settings: Settings) -> EmailInbox:
    if settings.email_mode.lower() == "smtp":
        return IMAPInbox(settings)
    return MailboxInbox(settings.mailbox_path)


def parse_date_header(value: str | None):  # pragma: no cover - helper
    if not value:
        return None
    try:
        return email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
