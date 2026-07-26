"""Wipe the database and the mock mailbox, then re-seed supplier master data."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db.base import get_session_factory, reset_db  # noqa: E402
from app.services.suppliers import load_suppliers_from_file  # noqa: E402
from app.settings import PROJECT_ROOT, get_settings  # noqa: E402


def main() -> None:
    settings = get_settings()

    reset_db()
    print("Database reset.")

    mailbox = settings.mailbox_path
    if mailbox.exists():
        for path in sorted(mailbox.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        print(f"Mailbox cleared: {mailbox}")

    with get_session_factory()() as session:
        count = load_suppliers_from_file(session, PROJECT_ROOT / "data" / "suppliers.json")
        session.commit()
    print(f"Seeded {count} suppliers.")


if __name__ == "__main__":
    main()
