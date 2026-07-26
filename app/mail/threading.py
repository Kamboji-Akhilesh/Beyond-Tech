"""Conversation threading.

Email threading in the wild is unreliable: suppliers reply from a colleague's
mailbox, strip `References`, or start a fresh compose window. So every outbound
subject carries an opaque token, e.g.

    [ACME-RFQ-9F3A2B41] Request for Quotation - 100 tonnes Cotton

and we resolve an inbound message to its thread by trying, in order:

1. the token in the subject (survives forwards, replies and address changes)
2. `In-Reply-To` / `References` against our own outbound Message-IDs
3. the sender address, if it uniquely identifies an open thread

Only if all three fail do we escalate to the LLM identity agent.
"""

from __future__ import annotations

import re
import secrets

TOKEN_PREFIX = "ACME-RFQ"
_TOKEN_RE = re.compile(rf"\[{TOKEN_PREFIX}-([A-Z0-9]{{8}})\]", re.IGNORECASE)


def new_thread_token() -> str:
    """Generate a fresh 8-hex-char thread token."""
    return secrets.token_hex(4).upper()


def format_subject(token: str, subject: str) -> str:
    """Prefix a subject with its thread tag, without double-tagging."""
    tag = f"[{TOKEN_PREFIX}-{token}]"
    if tag.lower() in subject.lower():
        return subject
    return f"{tag} {subject}"


def extract_token(*texts: str | None) -> str | None:
    """Return the first thread token found across the given strings."""
    for text in texts:
        if not text:
            continue
        match = _TOKEN_RE.search(text)
        if match:
            return match.group(1).upper()
    return None


def strip_quoted_reply(body: str) -> str:
    """Trim the quoted history a mail client appends below a reply.

    Keeps the agent's parsing focused on what the supplier actually wrote this
    time, which matters when the same thread has several rounds of quotes.
    """
    markers = (
        "\n-----Original Message-----",
        "\n________________________________",
        "\n--- Original message ---",
    )
    cut = len(body)
    for marker in markers:
        index = body.find(marker)
        if index != -1:
            cut = min(cut, index)

    # "On <date>, <someone> wrote:" — the Gmail/Outlook attribution line.
    attribution = re.search(r"\nOn .{0,120}wrote:\s*\n", body)
    if attribution:
        cut = min(cut, attribution.start())

    trimmed = body[:cut]

    # Drop a trailing run of '>' quoted lines if no marker matched.
    lines = trimmed.splitlines()
    while lines and lines[-1].lstrip().startswith(">"):
        lines.pop()

    return "\n".join(lines).strip() or body.strip()
