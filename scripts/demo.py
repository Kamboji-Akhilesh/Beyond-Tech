"""End-to-end demo: one command, no credentials, no API key required.

Runs the workflow engine and the supplier simulator in the same process, creates
a procurement for 100 tonnes of cotton, and narrates every state change until a
purchase order is confirmed.

    python scripts/demo.py --fresh

Add `--fresh` to wipe the database and mailbox first. Set GEMINI_API_KEY in
.env to run the agents on Gemini instead of the deterministic fallbacks.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app.db.base import get_session_factory, init_db, reset_db  # noqa: E402
from app.db.models import Procurement, Supplier  # noqa: E402
from app.domain.enums import ProcurementState  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from app.services import procurement as procurement_service  # noqa: E402
from app.services.suppliers import load_suppliers_from_file  # noqa: E402
from app.settings import PROJECT_ROOT, get_settings  # noqa: E402
from app.workflow.engine import WorkflowEngine  # noqa: E402
from scripts.simulate_supplier_replies import SupplierSimulator  # noqa: E402

BAR = "=" * 78


def wipe_mailbox(mailbox: Path) -> None:
    if not mailbox.exists():
        return
    for path in sorted(mailbox.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()


def seed(session_factory) -> None:
    with session_factory() as session:
        if session.execute(select(Supplier).limit(1)).scalar_one_or_none() is None:
            count = load_suppliers_from_file(session, PROJECT_ROOT / "data" / "suppliers.json")
            session.commit()
            print(f"Seeded {count} suppliers.\n")


def print_state(session_factory, reference: str, seen: set[str]) -> str:
    with session_factory() as session:
        procurement = session.execute(
            select(Procurement).where(Procurement.reference == reference)
        ).scalar_one()
        detail = procurement_service.procurement_detail(session, procurement)
        events = procurement_service.audit_timeline(session, procurement.id)

    for event in events:
        key = f"{event['id']}"
        if key in seen:
            continue
        seen.add(key)
        stamp = event["at"].strftime("%H:%M:%SZ")  # all timestamps are UTC
        print(f"  {stamp}  {event['actor']:<9} {event['action']:<32} {event['summary']}")

    return detail["state"]


def final_report(session_factory, reference: str) -> None:
    with session_factory() as session:
        procurement = session.execute(
            select(Procurement).where(Procurement.reference == reference)
        ).scalar_one()
        detail = procurement_service.procurement_detail(session, procurement)
        stats = procurement_service.system_stats(session)

    print(f"\n{BAR}\nRESULT: {detail['reference']} -> {detail['state'].upper()}\n{BAR}")

    print("\nSupplier threads")
    print(f"  {'supplier':<32} {'state':<14} {'price/t':>10} {'qty':>7} {'lead':>6} {'score':>7}")
    for thread in detail["threads"]:
        live = [q for q in thread["quotes"] if not q["superseded"]]
        quote = live[-1] if live else (thread["quotes"][-1] if thread["quotes"] else None)
        price = f"{quote['price_per_tonne']:,.2f}" if quote and quote["price_per_tonne"] else "-"
        qty = f"{quote['quantity_tonnes']:g}" if quote and quote["quantity_tonnes"] else "-"
        lead = f"{quote['lead_time_days']}d" if quote and quote["lead_time_days"] else "-"
        score = f"{quote['score']:.4f}" if quote and quote.get("score") else "-"
        name = f"{thread['supplier_code']} {thread['supplier_name']}"[:31]
        print(f"  {name:<32} {thread['state']:<14} {price:>10} {qty:>7} {lead:>6} {score:>7}")

    if detail["purchase_orders"]:
        print("\nPurchase orders")
        for order in detail["purchase_orders"]:
            print(
                f"  {order['po_number']}  {order['supplier_code']}  "
                f"{order['quantity_tonnes']:g}t @ {order['currency']} "
                f"{order['price_per_tonne']:,.2f}/t = {order['currency']} "
                f"{order['total_value']:,.2f}  [{order['status']}]"
            )
        totals = detail["totals"]
        print(
            f"\n  Awarded {totals['quantity_awarded']:g}t of {detail['quantity_tonnes']:g}t "
            f"for {detail['currency']} {totals['value_awarded']:,.2f}"
        )
    else:
        print("\nNo purchase orders were issued.")
        if detail["failure_reason"]:
            print(f"  Reason: {detail['failure_reason']}")

    print(f"\nSystem counters: {stats}")
    print(
        f"\nInspect further:\n"
        f"  GET /procurements/{detail['reference']}\n"
        f"  GET /procurements/{detail['reference']}/audit\n"
        f"  GET /procurements/{detail['reference']}/tasks\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the procurement workflow end to end")
    parser.add_argument("--fresh", action="store_true", help="Wipe the database and mailbox first")
    parser.add_argument("--quantity", type=float, default=100.0, help="Tonnes required")
    parser.add_argument("--grade", default="Shankar-6", help="Cotton grade required")
    parser.add_argument("--target-price", type=float, default=1_800.0, help="Internal target per tonne")
    parser.add_argument("--timeout", type=float, default=300.0, help="Give up after N seconds")
    parser.add_argument("--seed", type=int, default=7, help="Simulator price-jitter seed")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")  # the narration below is the interesting output

    if args.fresh:
        reset_db()
        wipe_mailbox(settings.mailbox_path)
        print("Database and mailbox reset.\n")
    else:
        init_db()

    session_factory = get_session_factory()
    seed(session_factory)

    engine = WorkflowEngine(settings=settings, session_factory=session_factory)
    simulator = SupplierSimulator(settings.mailbox_path, seed=args.seed)

    print(BAR)
    print("AGENTIC PROCUREMENT WORKFLOW - end-to-end demo")
    print(BAR)
    print(f"  email transport : {settings.email_mode} ({settings.mailbox_path})")
    print(f"  agents          : {'Gemini ' + settings.llm_model if engine.gateway.available else 'deterministic fallback (no GEMINI_API_KEY)'}")
    print(f"  requirement     : {args.quantity:g} tonnes of cotton, grade {args.grade}")
    print(BAR + "\n")

    engine.start()

    with session_factory() as session:
        procurement = procurement_service.create_procurement(
            session,
            grade=args.grade,
            quantity_tonnes=args.quantity,
            target_price_per_tonne=args.target_price,
            delivery_location="Coimbatore, India",
            notes="Machine-picked, moisture below 8%. Contamination-free bales required.",
        )
        session.commit()
        reference = procurement.reference

    print(f"Created {reference}\n")
    print("Timeline")
    print("-" * 78)

    seen: set[str] = set()
    deadline = time.time() + args.timeout
    state = ProcurementState.DRAFT.value

    try:
        while time.time() < deadline:
            simulator.run_once()
            state = print_state(session_factory, reference, seen)
            if ProcurementState(state).is_terminal:
                # Drain any trailing regret emails / audit rows.
                time.sleep(2)
                simulator.run_once()
                print_state(session_factory, reference, seen)
                break
            time.sleep(1.0)
        else:
            print(f"\n  ! timed out after {args.timeout:g}s in state '{state}'")
    finally:
        engine.stop()

    final_report(session_factory, reference)


if __name__ == "__main__":
    main()
