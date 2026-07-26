# Architecture

## The problem this shape solves

A procurement runs for days. RFQs go out, suppliers reply whenever they reply, deadlines
fire, a purchase order is issued and confirmed. The process must survive a deployment,
a crash, a duplicated email, and a model outage — and afterwards someone must be able to
ask "why did we award this supplier?" and get an answer.

That rules out holding the workflow in memory. Everything below follows from making the
workflow a **persisted state machine driven by a durable task queue**.

---

## Components

```
                    ┌──────────────────────────────────────────┐
   HTTP ───────────▶│  FastAPI  (create requests, read state)   │
                    └──────────────────┬───────────────────────┘
                                       │ enqueue
                    ┌──────────────────▼───────────────────────┐
                    │           SQLite / Postgres              │
                    │  procurements · supplier_threads · quotes│
                    │  email_messages · workflow_tasks · audit │
                    └───────┬──────────────────────┬───────────┘
                     claim  │                      │ ingest
                    ┌───────▼────────┐    ┌────────▼─────────┐
                    │ Task worker    │    │ Inbox poller     │
                    │ (leased claims)│    │ (IMAP or files)  │
                    └───────┬────────┘    └────────▲─────────┘
                            │                      │
              ┌─────────────▼──────────┐           │
              │ Agents                 │           │
              │  extractor  negotiator │           │
              │  composer   identity   │           │
              └─────────────┬──────────┘           │
                            │ send                 │
                    ┌───────▼──────────────────────┴─────┐
                    │ Email transport (SMTP or mock)     │
                    └────────────────────────────────────┘
```

The API is a thin control surface. It creates requests and reads state; it never drives
the workflow. The engine keeps running whether or not anyone is calling the API, which is
what makes the "long-running" requirement real rather than decorative.

---

## Workflow state machine

```
 draft ──▶ suppliers_matched ──▶ rfq_sent ──▶ evaluating ──┬──▶ negotiating ──┐
                                                           │                  │
                                                           │◀─────────────────┘
                                                           ▼
                                                        awarded ──▶ po_sent ──▶ completed
                                                           │            │
                                                           └──▶ failed ◀┘  (re-award on
                                                                            rejection or
                                                                            confirmation timeout)
```

Each procurement also carries one **thread per supplier** with its own state
(`awaiting_reply`, `quoted`, `clarifying`, `negotiating`, `declined`, `no_response`,
`awarded`, `po_confirmed`, …). Supplier conversations advance independently, which is what
makes simultaneous replies a non-event: each is a separate queued task touching a separate
thread row.

### Steps

| Task | Trigger | Does |
|---|---|---|
| `match_suppliers` | request created | Filters and ranks the supplier database, opens one thread per supplier |
| `send_rfq` | one per thread | Composes and sends the RFQ; schedules the reminder |
| `supplier_reminder` | reminder deadline | Chases a silent supplier |
| `rfq_deadline` | quote window closes | Marks silent threads `no_response`, triggers evaluation |
| `process_inbound` | one per received email | Extracts terms, routes by intent |
| `evaluate_quotes` | all threads settled, or deadline | Ranks; decides negotiate vs award |
| `send_negotiation` | one per counter-offer | Sends the counter-offer |
| `award_and_send_po` | evaluation complete | Allocates quantity, creates POs, sends them |
| `po_deadline` | confirmation window closes | Treats silence as rejection and re-awards |
| `notify_unsuccessful` | after award | Regret emails |

Evaluation is scheduled from two directions — the deadline task **and** a check after each
reply that fires as soon as every supplier is accounted for. The `idempotency_key`
(`evaluate:{id}:r{round}`) means whichever arrives first wins and the second is a no-op.

---

## Durability

This is the part that matters most, so it is worth being precise about.

### Every step is a row

`workflow_tasks` holds the kind, JSON payload, scheduled time, attempt count, last error
and lease. Nothing is scheduled with `sleep()` or an in-memory timer. Restarting the
process loses nothing because there was never anything to lose.

### Leased claims are the crash-recovery mechanism

A worker claims a task with a compare-and-swap:

```sql
UPDATE workflow_tasks
   SET status='running', lease_owner=?, lease_expires_at=?
 WHERE id=?
   AND ( (status='pending' AND run_at <= now)
      OR (status='running' AND lease_expires_at < now) )
```

`rowcount == 1` means the claim succeeded. Two consequences:

* Multiple workers (threads, processes, pods) can share a queue safely.
* A worker that dies mid-step leaves the row `running` with a lease that expires. The
  second clause of the `WHERE` re-claims it. **There is no startup recovery routine** —
  recovery is the steady-state path, which means it is exercised constantly rather than
  only during an incident.

`test_expired_lease_is_reclaimed_after_a_crash` asserts both halves: a live lease is not
stolen, an expired one is.

### Idempotency at three levels

| Level | Mechanism | Prevents |
|---|---|---|
| Scheduling | `workflow_tasks.idempotency_key` unique | The same logical step queued twice |
| Sending | `email_messages.idempotency_key` unique + reserve-then-send | The same email sent twice |
| Receiving | `email_messages.rfc_message_id` unique | A redelivered inbound email processed twice |

**Reserve-then-send** is the interesting one, because sending is the only irreversible
action in the system:

1. Insert an `email_messages` row with the idempotency key and a **pre-generated
   Message-ID**, and commit.
2. Send, handing the transport that exact Message-ID.
3. Mark the row `processed`.

Crash between 1 and 3 and the retry re-sends *the identical message with the same
Message-ID*, which a receiving MTA can dedupe. That is the strongest guarantee SMTP
allows — exactly-once delivery is not on the menu, so the design makes at-least-once
harmless instead of pretending otherwise.

### Handler discipline

Because delivery is at-least-once, every handler is written to be re-runnable:

```
1. re-read state; return early if the effect is already visible
2. perform the side effect (idempotent)
3. mutate state and schedule what comes next
```

The ordering matters. Side effects happen *before* the state change that would make a
retry skip them, so a crash in between replays a send that gets deduplicated — rather than
marking the step done and silently dropping the email.

### Retries and dead-lettering

Failures retry with exponential backoff and jitter (5s → 300s cap). After `max_attempts`
the task is marked `dead` and written to the audit log for a human. `PermanentTaskError`
skips the retry budget entirely for failures retrying cannot fix. Nothing spins forever.

---

## Where the AI is, and where it deliberately is not

The split is: **the model reads and writes prose; arithmetic decides how money is spent.**

| Job | Owner | Why |
|---|---|---|
| Parsing a supplier reply | Gemini | Prose, tables and PDFs; no parser generalises here |
| Answering a supplier's question | Gemini | Needs to read the question |
| Negotiation strategy | Gemini, guard-railed | Genuine judgement about who is worth another round |
| Email tone | Gemini, verified | The numbers come from a template |
| **Ranking and award** | **Deterministic code** | Must be reproducible, explainable and auditable |
| **Purchase order body** | **Template only** | Contractual document |

Every agent has a deterministic fallback and the gateway degrades rather than throws, so a
model outage slows procurement down instead of stopping it. The demo runs entirely on those
fallbacks when no API key is set — which also means the fallback path is continuously
tested rather than being dead code.

### Guard rails

*Extraction* — `response_mime_type: application/json` plus a `response_json_schema` pins
the JSON shape server-side, so a malformed reply is not something the parser has to
tolerate. Then every number is **grounded**:
it must actually appear in the source text, or confidence is capped at 0.45 and the field
flagged. This catches the specific failure where a model carries our own target price over
from the RFQ into the supplier's "quote". Low confidence also discounts the ranking score,
so an uncertain read cannot beat a confident one on a hair's-breadth margin.

*Negotiation* — the model proposes, the code disposes. A counter-offer is clamped to
≥ 85% of the quoted price and can never exceed it; a proposal saving less than 2% is
downgraded to "accept as is"; a decision naming an unknown supplier is dropped. Rounds are
capped.

*Composition* — the template contains every commercial fact; the model only rewrites for
tone. The result is checked for the tokens that must survive (reference, prices) and the
template is sent instead if any went missing. The PO is never rewritten at all.

*Identity resolution* — used only after deterministic matching fails, and below 0.75
confidence the email is **parked for a human**. Attaching a quote to the wrong supplier is
far worse than leaving one unmatched, so the tie-break goes to doing nothing.

### Gemini specifics

All model access goes through one file, `app/agents/llm.py`, so the provider is a single
seam rather than something smeared across four agents.

* **API surface** — `client.models.generate_content` from `google-genai`. The newer
  `client.interactions` endpoint exists in the SDK but takes an untyped passthrough body,
  which trades away type checking for nothing we need here.
* **Structured output** — `response_mime_type="application/json"` with a
  `response_json_schema`. Gemini's JSON Schema subset documents `anyOf` but **not**
  type-arrays, so nullable fields are declared as
  `{"anyOf": [{"type": "number"}, {"type": "null"}]}` via the `nullable()` helper rather
  than `{"type": ["number", "null"]}`.
* **Thinking** — Gemini 3.x takes a `thinking_level` (`minimal`/`low`/`medium`/`high`)
  rather than a token budget. Extraction runs at `minimal` because it is transcription,
  not reasoning; negotiation and identity resolution run at the configured level
  (`LLM_THINKING_LEVEL`, default `high`) because they are genuine judgement calls. The SDK
  only *warns* on an unrecognised level and passes it through, so the gateway validates it
  and falls back rather than letting a typo in `.env` reach the API.
* **Failure handling** — a safety block or a hit token cap comes back as a *successful*
  response with no usable text, so `_response_text` inspects `prompt_feedback` and
  `finish_reason` and raises `LLMError` (which triggers the deterministic fallback)
  instead of returning an empty string. Retries cover `ServerError` and 429s; other 4xx
  fail immediately, since they will fail identically forever.

---

## Ranking

Deterministic, weighted, and persisted per quote so the decision can be re-read later:

```
score = 0.40·price + 0.15·coverage + 0.15·lead_time
      + 0.20·performance + 0.10·payment_terms
      (× a 0.85–1.00 factor for extraction confidence)
```

Price and lead time are scored as **`best / value`**, not min–max normalised. Min–max
rescales whatever spread happens to be present, so with two quotes 2% apart the cheaper
one takes the full price weight and the other takes zero — a rounding difference decides
the award. A ratio keeps the score proportional to the real economic difference. This was
caught by `test_price_is_not_the_only_factor`, where a supplier 2.7% cheaper but with a
90-day lead time and a 0.4 performance record was winning.

Payment terms are parsed to an effective credit period, so `100% advance` scores as −30
days and ranks below cash-on-delivery.

**Award allocation** takes the ranked list and fills the requested quantity greedily,
skipping any supplier whose MOQ exceeds what is left. If no single supplier can cover the
order it splits across several; if the market cannot cover it at all, the shortfall is
reported rather than quietly under-ordering.

---

## Email threading

Threading in the wild is unreliable — suppliers reply from a colleague's mailbox, strip
`References`, or open a fresh compose window. Resolution is tried in cost order:

1. **Thread token** — every outbound subject carries `[ACME-RFQ-9F3A2B41]`. Survives
   forwards, replies and address changes.
2. **`In-Reply-To` / `References`** against our own outbound Message-IDs.
3. **Sender address** already known on exactly one open thread.
4. **LLM identity agent** — conservative; parks the email if unsure.

Quoted history is stripped before parsing so a negotiation round is not re-read as a new
quote containing our own counter-offer.

---

## Audit trail

`audit_events` is append-only and written **in the same transaction as the change it
describes**, so the log cannot drift from reality if the process dies mid-step. It records
state transitions, every email, every extraction (with confidence, method, and what was
missing), the full ranking with per-criterion breakdown, negotiation decisions and their
rationale, and every dead task.

`GET /procurements/{ref}/audit` answers "why did we award this supplier?" without reading
the code.

---

## Failure modes

| Failure | Behaviour |
|---|---|
| Process crash mid-step | Lease expires; another worker re-claims. Emails deduplicate on Message-ID |
| SMTP down | Task retries with backoff; dead-letters after 5 attempts with an audit entry |
| IMAP down | Poller logs and retries next tick; no state change |
| Gemini down / no key | Every agent falls back to deterministic logic; workflow continues |
| Gemini returns nonsense | Grounding check catches ungrounded numbers; guard rails clamp negotiation; composition falls back to the template |
| Duplicate inbound email | Unique `rfc_message_id`; second delivery is a no-op |
| Unparseable email | Quarantined (mock) or flagged read (IMAP) so it cannot wedge the poller |
| Supplier never replies | Reminder → deadline → excluded from evaluation |
| No usable quotes | Procurement fails cleanly with a reason, rather than hanging |
| PO rejected or unconfirmed | Automatic re-award to the next-best supplier, excluding the ones that fell through |
| All suppliers exhausted | `failed` with an escalation audit entry |

---

## Known limitations

Honest list of what a PoC leaves out.

* **No authentication on the API.** Fine for a PoC, obviously not for production.
* **SQLite by default.** WAL plus a busy timeout makes it work here, but the write lock is
  the bottleneck under real concurrency. `DATABASE_URL` swaps in Postgres unchanged; the
  task claim is a plain compare-and-swap, not a SQLite-specific trick.
* **One worker process.** The lease protocol already supports many; there is just no
  supervisor here.
* **No currency conversion.** Quotes in a different currency are recorded but compared
  naively. Real ranking needs an FX rate at a defined valuation date.
* **PO is an email, not a document.** A production system would attach a signed PDF and
  push the order to an ERP.
* **Prompt-injection surface.** Supplier emails are untrusted input reaching the model.
  The guard rails limit blast radius — the model cannot set a price that is not in the
  email, cannot exceed the negotiation floor, and cannot alter a PO — but a hardened
  deployment would also isolate inbound content in the prompt and run an output classifier.
* **`--fresh` is destructive** and has no confirmation prompt; it is a demo convenience.

---

## What I would change for production

1. **Postgres + `SELECT … FOR UPDATE SKIP LOCKED`** for the claim, and run N workers.
2. **Split the queue** — a slow model call should not sit behind an email send. Separate
   queues with separate concurrency and separate dead-letter handling.
3. **Human-in-the-loop above a value threshold.** An agent issuing a six-figure PO
   unsupervised is a policy decision, not a technical one; the state machine already has
   the natural pause point at `awarded`.
4. **Idempotency keys on the API** so a retried `POST /procurements` cannot create two
   requests.
5. **Metrics and alerting** on dead tasks, unmatched inbound email, and extraction
   confidence — the three signals that say the agent is quietly getting something wrong.
6. **Evaluation set** of real supplier replies, with regression tests on extraction
   accuracy, so a prompt or model change is measured rather than hoped about.
