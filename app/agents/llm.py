"""Gemini gateway.

Two entry points:

* `structured()` — constrains the model to emit JSON matching a schema
  (`response_mime_type` + `response_json_schema`). Used for parsing supplier
  replies and negotiation decisions.
* `compose()`   — free text. Used for drafting email bodies.

The gateway degrades rather than fails. If no API key is configured, or the API
is unreachable after retries, `available` is False / `LLMError` is raised, and
every agent falls back to a deterministic rule-based implementation. A model
outage slows the workflow down; it does not stop procurement.

Implementation note: this uses `client.models.generate_content`, the typed
Generative Language surface of `google-genai`. The newer `client.interactions`
endpoint exists in the SDK but takes an untyped passthrough request body, so it
gives up compile-time and IDE checking for no benefit here.
"""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any

from app.settings import Settings

logger = logging.getLogger(__name__)

# Gemini's thinking control. Gemini 3.x models take a level rather than a token
# budget; "minimal" is as close to off as 3.x allows.
_VALID_THINKING_LEVELS = {"minimal", "low", "medium", "high"}


class LLMError(RuntimeError):
    """The model could not produce a usable answer. Callers fall back."""


def nullable(json_type: str, description: str) -> dict[str, Any]:
    """A nullable field for `response_json_schema`.

    Gemini's JSON Schema subset documents `anyOf` but not type-arrays, so
    `{"type": ["number", "null"]}` is not a safe way to say "optional".
    """
    return {
        "anyOf": [{"type": json_type}, {"type": "null"}],
        "description": description,
    }


class LLMGateway:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model
        self.thinking_level = (
            settings.llm_thinking_level
            if settings.llm_thinking_level in _VALID_THINKING_LEVELS
            else "high"
        )
        self._client: Any | None = None
        self._types: Any | None = None
        self._errors: Any | None = None
        self._init_error: str | None = None

        if not settings.llm_enabled:
            self._init_error = "GEMINI_API_KEY not set"
            logger.warning(
                "No GEMINI_API_KEY configured - agents will run in deterministic "
                "rule-based mode. Set the key to enable Gemini."
            )
            return

        try:
            from google import genai
            from google.genai import errors, types

            self._types = types
            self._errors = errors
            self._client = genai.Client(api_key=settings.resolved_gemini_key)
            logger.info(
                "Gemini gateway ready (model=%s, thinking=%s)",
                self.model,
                self.thinking_level,
            )
        except Exception as exc:  # pragma: no cover - import/config failure
            self._init_error = str(exc)
            logger.error("Could not initialise the Gemini client: %s", exc)

    @property
    def available(self) -> bool:
        return self._client is not None

    # -- structured extraction ---------------------------------------------

    def structured(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_tokens: int = 4096,
        thinking_level: str = "minimal",
    ) -> dict[str, Any]:
        """Constrain the response to `schema` and return it as a dict."""
        if self._client is None:
            raise LLMError(f"LLM unavailable: {self._init_error}")

        types = self._types
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            response_json_schema=schema,
            # Callers default to "minimal": extraction is a transcription task,
            # not a reasoning one, and minimal thinking keeps latency and cost
            # down across many supplier replies.
            thinking_config=self._thinking(thinking_level),
        )

        response = self._call(contents=user, config=config)
        text = self._response_text(response)

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model returned invalid JSON: {exc}") from exc

        if not isinstance(payload, dict):
            raise LLMError(f"Model returned a {type(payload).__name__}, expected an object")
        return payload

    # -- free-text composition ---------------------------------------------

    def compose(self, *, system: str, user: str, max_tokens: int = 2048) -> str:
        """Return plain text (used for email bodies and negotiation rationale)."""
        if self._client is None:
            raise LLMError(f"LLM unavailable: {self._init_error}")

        types = self._types
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            thinking_config=self._thinking(self.thinking_level),
        )

        response = self._call(contents=user, config=config)
        text = self._response_text(response).strip()
        if not text:
            raise LLMError("Model returned an empty completion")
        return text

    # -- internals ----------------------------------------------------------

    def _thinking(self, level: str) -> Any:
        """Build a ThinkingConfig, rejecting typos.

        The SDK only *warns* on an unknown level and passes it through, so an
        invalid value in `.env` would otherwise reach the API silently.
        """
        normalised = (level or "").strip().lower()
        if normalised not in _VALID_THINKING_LEVELS:
            logger.warning(
                "Unknown thinking level %r; falling back to %r", level, self.thinking_level
            )
            normalised = self.thinking_level
        return self._types.ThinkingConfig(thinking_level=normalised.upper())

    def _call(self, *, contents: str, config: Any):
        """Invoke the model with backoff on transient failures."""
        errors = self._errors
        attempts = max(1, self.settings.llm_max_retries)
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                return self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except errors.ServerError as exc:
                last_exc = exc
            except errors.ClientError as exc:
                # 429 is the only client error worth retrying; 400/401/403 will
                # fail identically forever.
                if getattr(exc, "code", None) != 429:
                    raise LLMError(f"Gemini rejected the request: {exc}") from exc
                last_exc = exc
            except errors.APIError as exc:
                last_exc = exc
            except (ConnectionError, TimeoutError, OSError) as exc:
                last_exc = exc

            delay = min(30.0, (2**attempt) + random.uniform(0, 1))
            logger.warning(
                "Gemini call failed (%s), retrying in %.1fs [%d/%d]",
                type(last_exc).__name__,
                delay,
                attempt + 1,
                attempts,
            )
            time.sleep(delay)

        raise LLMError(f"Gemini unreachable after {attempts} attempts: {last_exc}")

    @staticmethod
    def _response_text(response: Any) -> str:
        """Pull text out of a response, turning refusals into a clear error.

        A safety block or a hit token cap comes back as a *successful* response
        with no usable text, so the reason has to be read off the candidate
        rather than caught as an exception.
        """
        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise LLMError(f"Prompt blocked by safety filters: {feedback.block_reason}")

        text = getattr(response, "text", None)
        if text:
            return text

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            reason = getattr(candidates[0], "finish_reason", None)
            if reason is not None and str(reason).upper().endswith("MAX_TOKENS"):
                raise LLMError("Response hit the output token limit before completing")
            raise LLMError(f"Model returned no text (finish_reason={reason})")

        raise LLMError("Model returned no candidates")


def json_snippet(value: Any, limit: int = 4000) -> str:
    """Compact JSON for embedding in a prompt, truncated to stay cheap."""
    text = json.dumps(value, default=str, indent=2, sort_keys=True)
    if len(text) > limit:
        return text[:limit] + "\n... (truncated)"
    return text


_gateway: LLMGateway | None = None


def get_gateway(settings: Settings | None = None) -> LLMGateway:
    """Process-wide singleton — the Gemini client is thread-safe and pooled."""
    global _gateway
    if _gateway is None:
        from app.settings import get_settings

        _gateway = LLMGateway(settings or get_settings())
    return _gateway
