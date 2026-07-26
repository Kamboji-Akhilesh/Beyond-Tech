"""Application configuration, loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Core ---------------------------------------------------------------
    database_url: str = "sqlite:///./data/procurement.db"
    log_level: str = "INFO"

    # --- LLM ----------------------------------------------------------------
    # GOOGLE_API_KEY is accepted as an alias, since that is what the google-genai
    # SDK reads by default and many environments already set it.
    gemini_api_key: str | None = None
    google_api_key: str | None = None
    llm_model: str = "gemini-3.6-flash"
    llm_thinking_level: str = "high"  # minimal | low | medium | high
    llm_max_retries: int = 4

    # --- Email --------------------------------------------------------------
    email_mode: str = "mock"  # "mock" | "smtp"
    mailbox_dir: str = "./data/mailbox"

    buyer_email: str = "procurement@acme-textiles.example"
    buyer_name: str = "ACME Textiles Procurement Bot"

    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_starttls: bool = True

    imap_host: str = "imap.gmail.com"
    imap_port: int = 993
    imap_username: str = ""
    imap_password: str = ""
    imap_folder: str = "INBOX"

    # --- Workflow timing ----------------------------------------------------
    worker_poll_seconds: float = 1.0
    inbox_poll_seconds: float = 1.0
    task_lease_seconds: int = 60
    rfq_reminder_seconds: int = 45
    rfq_deadline_seconds: int = 90
    po_confirmation_deadline_seconds: int = 120
    max_negotiation_rounds: int = 1

    @property
    def mailbox_path(self) -> Path:
        path = Path(self.mailbox_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    @property
    def resolved_gemini_key(self) -> str | None:
        return self.gemini_api_key or self.google_api_key

    @property
    def llm_enabled(self) -> bool:
        """True when a Gemini key is configured; otherwise the fallbacks run."""
        return bool(self.resolved_gemini_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
