"""The only module that talks to the LLM provider (Gemini).

Everything else calls LLMClient.generate / generate_json. To change provider or model,
change this file and the .env settings, nothing else.
"""
from __future__ import annotations

import json
import random
import re
import threading
import time

from .config import Config


class LLMError(Exception):
    pass


def parse_json(text: str) -> dict:
    """Extract a JSON object from a model reply (handles ```json fences and extra text)."""
    if not text:
        raise LLMError("empty reply")
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise LLMError(f"no JSON object in reply: {text[:120]!r}")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON: {exc}") from exc


class LLMClient:
    def __init__(self, cfg: Config, client=None):
        self.cfg = cfg
        self._client = client  # injectable for tests
        self._lock = threading.Lock()
        self._next_call_at = 0.0
        self.usage = {"calls": 0, "failed_calls": 0, "input_tokens": 0, "output_tokens": 0}

    def _get_client(self):
        if self._client is None:
            from google import genai  # imported lazily so the tests (which use a fake client) never need it

            self._client = genai.Client(api_key=self.cfg.api_key)
        return self._client

    def _throttle(self) -> None:
        """Space calls at least llm_min_interval seconds apart (all threads share the schedule)."""
        gap = self.cfg.llm_min_interval
        if gap <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_call_at - now)
            self._next_call_at = max(now, self._next_call_at) + gap
        if wait:
            time.sleep(wait)

    def generate(self, prompt: str, json_mode: bool = False) -> str:
        last_error: Exception | None = None
        for attempt in range(self.cfg.llm_retries):
            try:
                self._throttle()
                kwargs = {}
                if json_mode:
                    from google.genai import types

                    kwargs["config"] = types.GenerateContentConfig(
                        response_mime_type="application/json"
                    )
                response = self._get_client().models.generate_content(
                    model=self.cfg.model, contents=prompt, **kwargs
                )
                text = getattr(response, "text", None)
                if not text:
                    raise LLMError("empty response")
                self._record_usage(response)
                return text
            except Exception as exc:  # network errors, 429 rate limits, empty replies...
                last_error = exc
                with self._lock:
                    self.usage["failed_calls"] += 1
                if attempt < self.cfg.llm_retries - 1:
                    time.sleep(self.cfg.llm_backoff * (2**attempt) + random.random() * 0.3)
        raise LLMError(f"LLM call failed after {self.cfg.llm_retries} attempts: {last_error}")

    def generate_json(self, prompt: str) -> dict:
        return parse_json(self.generate(prompt, json_mode=True))

    def _record_usage(self, response) -> None:
        meta = getattr(response, "usage_metadata", None)
        with self._lock:
            self.usage["calls"] += 1
            if meta is not None:
                self.usage["input_tokens"] += getattr(meta, "prompt_token_count", 0) or 0
                self.usage["output_tokens"] += getattr(meta, "candidates_token_count", 0) or 0


def as_bool(value) -> bool:
    """Models sometimes return booleans as strings ("false"); treat those correctly."""
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def build_llm(cfg: Config) -> LLMClient:
    """The Gemini client. Fails fast when the key or model is missing."""
    if not (cfg.api_key and cfg.model):
        raise LLMError("GEMINI_API_KEY and LLM_MODEL must be set in .env")
    return LLMClient(cfg)
