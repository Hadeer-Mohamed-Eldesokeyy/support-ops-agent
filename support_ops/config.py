"""Central configuration. Values come from environment variables (.env) and keyword overrides."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

INTENTS = [
    "order_status",
    "return_policy",
    "shipping_info",
    "payment_methods",
    "warranty",
    "complaint",
    "other",
]
KB_TOPICS = ["return_policy", "shipping_info", "payment_methods", "warranty"]
LANGUAGES = ["ar", "en", "arabizi"]


@dataclass
class Config:
    api_key: str = ""
    model: str = ""
    llm_retries: int = 3
    llm_backoff: float = 1.0
    llm_min_interval: float = 0.0  # seconds between LLM calls (helps with free-tier rate limits)
    top_k: int = 2
    escalation_threshold: float = 0.6
    confidence_threshold: float = 0.45
    data_dir: Path = BASE_DIR / "data"

    @property
    def kb_dir(self) -> Path:
        return Path(self.data_dir) / "kb"

    @property
    def orders_db(self) -> Path:
        return Path(self.data_dir) / "orders.db"


def load_config(**overrides) -> Config:
    # Re-read .env on every call so a changed key or model takes effect without restarting the app.
    load_dotenv(BASE_DIR / ".env", override=True)
    base = dict(
        api_key=os.getenv("GEMINI_API_KEY", ""),
        model=os.getenv("LLM_MODEL", ""),
        llm_min_interval=float(os.getenv("LLM_MIN_INTERVAL", "0") or 0),
    )
    base.update({k: v for k, v in overrides.items() if v is not None})
    cfg = Config(**base)
    cfg.data_dir = Path(cfg.data_dir)
    return cfg
