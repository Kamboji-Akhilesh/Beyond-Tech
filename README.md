# Agentic Procurement Workflow

An AI agent that runs a procurement end to end — from "I need 100 tonnes of cotton" to a
confirmed purchase order — with **every supplier interaction happening over email**.

The agent matches suppliers, sends RFQs in parallel, parses whatever comes back (prose,
tables, PDF attachments), answers supplier questions, negotiates, ranks the offers,
issues a purchase order, and closes the file when the supplier confirms. It survives
process restarts, retries transient failures, never sends the same email twice, and
records why it did everything in an append-only audit log.

```
Production Manager → Match suppliers → Send RFQs → Receive replies → Extract terms
                            ↓                                              ↓
                     Mark complete ← Confirm PO ← Send PO ← Rank ← (Negotiate)
```

---

## Quick start

**Requires Python 3.10 or newer** — the `google-genai` SDK does not publish 2.x wheels for
3.9. Check with `python -V`; on many machines the bare `python` is an older interpreter
than you expect, so the commands below name the version explicitly.

Runs with **no API key and no email credentials**. Three commands:

```bash
py -3.11 -m venv .venv && .venv/Scripts/activate     # Windows
# python3.11 -m venv .venv && source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt

python scripts/demo.py --fresh
```

That runs the whole workflow against a file-backed mailbox and a scripted set of twelve
suppliers, and finishes in about 40 seconds. You will see the live timeline, the ranking,
and the final purchase order:

```
09:53:32Z  agent   quote.recorded          SUP-002 quoted USD 1,744.17/t for 55t, 28d lead time (partial: 45t short)
09:53:33Z  agent   negotiation.sent        Counter-offered SUP-001 at USD 1,743.49/t (was 1,835.25)
09:53:33Z  agent   quotes.ranked           Ranked 8 quote(s); leader SUP-001 at score 0.8792
09:53:33Z  agent   po.issued               Issued PO-PR-2026-3434-R0-01 to SUP-001: 100t at USD 1,725.13/t
09:53:34Z  supplier po.confirmed           SUP-001 confirmed PO-PR-2026-3434-R0-01
09:53:34Z  engine  procurement.completed   100t secured for USD 172,513.00
```

### Running it as a service instead

```bash
# terminal 1 — the API and the workflow engine
uvicorn app.main:app --reload

# terminal 2 — the suppliers
python scripts/simulate_supplier_replies.py --watch

# terminal 3 — kick off a procurement
curl -X POST http://127.0.0.1:8000/procurements \
  -H "content-type: application/json" \
  -d '{"grade":"Shankar-6","quantity_tonnes":100,"target_price_per_tonne":1800,
       "delivery_location":"Coimbatore, India"}'
```

Then watch it at `http://127.0.0.1:8000/docs`, or:

```bash
curl http://127.0.0.1:8000/procurements/PR-2026-XXXX/audit
```

Sent and received mail lands as readable `.eml` files under `data/mailbox/`.

### Turning on Gemini

Copy `.env.example` to `.env` and set `GEMINI_API_KEY`. Every agent then runs on
`gemini-3.6-flash` instead of its deterministic fallback. Nothing else changes — the same
demo command works.

### Using real email

Set these in `.env` and the same code sends over SMTP and reads over IMAP:

```ini
EMAIL_MODE=smtp
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USERNAME=you@gmail.com
SMTP_PASSWORD=<gmail app password>
IMAP_HOST=imap.gmail.com
IMAP_USERNAME=you@gmail.com
IMAP_PASSWORD=<gmail app password>
BUYER_EMAIL=you@gmail.com
```

Also raise the timing values (`RFQ_DEADLINE_SECONDS` etc.) — the defaults are seconds so
the demo finishes quickly; in production they would be hours or days.

---

## How it handles the awkward cases

Every scenario below is exercised by `scripts/demo.py` and asserted in
`tests/test_workflow.py::TestEndToEnd::test_edge_cases_are_all_exercised`.

| Scenario | Persona | How it is handled |
|---|---|---|
| Supplier has only part of the quantity | SUP-002 | Recorded as a valid partial quote; coverage reduces its score, and the award can be **split** across suppliers to reach 100t |
| Quotation arrives as a PDF | SUP-003 | Text extracted with `pypdf` and appended to the email body before parsing. An image-only PDF is reported as such, not silently read as empty |
| Supplier asks a question first | SUP-004 | The agent answers **only from the requirement record**, then re-invites the quote; the thread stays open |
| Supplier never replies | SUP-005 | Reminder at the halfway mark, then the deadline task marks the thread `no_response` and evaluation proceeds without it |
| Supplier replies from a different address | SUP-006 | Matched by the `[ACME-RFQ-xxxx]` token in the subject; the new address is remembered on the thread |
| Different address **and** a fresh subject | SUP-007 | Falls through to sender-domain matching, then to the LLM identity agent. Below 0.75 confidence the mail is parked for a human rather than attached to a guess |
| Supplier declines | SUP-008 | Thread closed as `declined`, excluded from ranking |
| Price **increases** after negotiation | SUP-009 | The revised quote supersedes the old one and is re-ranked on its merits — it loses |
| Duplicate email delivery | SUP-010 | Unique index on `rfc_message_id`; the second delivery is a no-op |
| MOQ larger than the order | SUP-011 | Hard-filtered before the RFQ goes out |
| Several suppliers reply at once | all | Each reply is an independent queued task; state transitions are per-thread |
| **Process crashes mid-workflow** | — | Task leases expire and another worker re-claims the step. See `test_workflow_resumes_after_a_restart` |

---

## Configuration

Everything has a working default; `.env` is optional. Full list in `.env.example`.

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | *(unset)* | Unset → deterministic rule-based agents |
| `LLM_MODEL` | `gemini-3.6-flash` | |
| `EMAIL_MODE` | `mock` | `mock` (file mailbox) or `smtp` (real SMTP + IMAP) |
| `DATABASE_URL` | `sqlite:///./data/procurement.db` | Any SQLAlchemy URL; Postgres works unchanged |
| `RFQ_REMINDER_SECONDS` | `45` | Chase a silent supplier |
| `RFQ_DEADLINE_SECONDS` | `90` | Close the quote window |
| `PO_CONFIRMATION_DEADLINE_SECONDS` | `120` | Re-award if the PO is not confirmed |
| `MAX_NEGOTIATION_ROUNDS` | `1` | |
| `TASK_LEASE_SECONDS` | `60` | How long a crashed worker's task stays locked |

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/procurements` | Create a request; the workflow starts immediately |
| `GET` | `/procurements` | List, optionally filtered by `state` |
| `GET` | `/procurements/{ref}` | Full state: threads, quotes, scores, purchase orders |
| `GET` | `/procurements/{ref}/audit` | Append-only history of every decision |
| `GET` | `/procurements/{ref}/tasks` | Durable queue — the first place to look if something is stuck |
| `GET` | `/procurements/{ref}/threads/{id}` | Full email conversation with one supplier |
| `POST` | `/procurements/{ref}/cancel` | Stop a running procurement |
| `GET` | `/suppliers` | Supplier master data |
| `GET` | `/stats`, `/health` | Counters and liveness |

Interactive docs at `/docs`.

---

## Tests

```bash
python -m pytest -q        # 56 tests, ~4 seconds
```

Covering:

* **`test_ranking.py`** — scoring, MOQ disqualification, split awards, payment-term parsing,
  determinism.
* **`test_extraction.py`** — reply parsing, unit conversion, the hallucination-grounding
  check, thread-token round-trips, quoted-history stripping.
* **`test_workflow.py`** — idempotent scheduling and sending, duplicate inbound suppression,
  retry with backoff, dead-lettering, **crash recovery via lease expiry**, a full
  end-to-end procurement, and **resuming with a brand-new engine instance**.

The workflow tests drive the engine synchronously rather than racing a background thread,
so they are deterministic.

---

## Layout

```
app/
  agents/       Gemini agents: extractor, negotiator, composer, identity resolver
                (each with a deterministic fallback)
  db/           SQLAlchemy models — the durable state of the system
  mail/         MIME build/parse, PDF text extraction, SMTP + IMAP + mock adapters
  services/     ranking, supplier matching, idempotent mailer, audit log
  workflow/     durable task queue engine + the step handlers (the state machine)
  main.py       FastAPI application
data/
  suppliers.json    dummy supplier master data
  mailbox/          the mock mailbox (readable .eml files)
scripts/
  demo.py                       one-command end-to-end run
  simulate_supplier_replies.py  the twelve supplier personas
  reset.py                      wipe and re-seed
tests/
```

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the design: the durability model, why
ranking is deterministic while parsing is not, the guard rails around each agent, and the
known limitations.
