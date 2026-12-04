"""Data sources used by the support agent.

1. Knowledge base: PDF and Markdown policy files, one folder per business.
2. Orders: a SQLite database, reached only through get_order_status (the "tool").
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .text import normalize


# ---------------------------------------------------------------- knowledge base
@dataclass
class Chunk:
    business_id: str
    topic: str  # return_policy | shipping_info | payment_methods | warranty
    lang: str  # en | ar
    source: str  # file name + chunk number
    text: str


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", text) if s.strip()]


def _chunk_text(text: str, window: int = 2) -> list[str]:
    sentences = _split_sentences(text)
    return [" ".join(sentences[i : i + window]) for i in range(0, len(sentences), window)]


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    lines = text.splitlines()
    if lines and len(lines[0]) < 60 and not lines[0].rstrip().endswith((".", "!", "?")):
        text = "\n".join(lines[1:])  # drop the document title so it does not merge into the first sentence
    return text


def load_kb(kb_dir: Path, on_error: Optional[Callable[[str], None]] = None) -> list[Chunk]:
    """Reads every PDF/MD/TXT policy file. A broken file is logged and skipped, never fatal."""
    chunks: list[Chunk] = []
    files = [path for business_dir in sorted(p for p in Path(kb_dir).iterdir() if p.is_dir())
             for path in sorted(business_dir.iterdir()) if path.suffix.lower() in {".pdf", ".md", ".txt"}]
    for path in files:
        try:
            if path.suffix.lower() == ".pdf":
                text = _read_pdf(path)
            else:
                text = re.sub(r"^#.*$", "", path.read_text(encoding="utf-8"), flags=re.M)
            stem = path.stem  # e.g. return_policy_en
            topic, _, lang = stem.rpartition("_")
            if not text.strip():
                raise ValueError("file has no extractable text")
            for number, piece in enumerate(_chunk_text(text), start=1):
                chunks.append(Chunk(path.parent.name, topic, lang, f"{path.name}#{number}", piece))
        except Exception as exc:  # corrupted/empty file: skip it and keep going
            if on_error:
                on_error(f"skipped KB file {path.name}: {exc}")
    return chunks


# ---------------------------------------------------------------- orders ("tool" backend)
class OrdersDB:
    """Read-only access to the orders database. Every lookup checks the business id."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def get_order_status(self, order_id: str, business_id: str) -> dict:
        with sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True) as con:
            con.row_factory = sqlite3.Row
            row = con.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if row is None:
            return {"ok": False, "error": "not_found"}
        if row["business_id"] != business_id:
            return {"ok": False, "error": "forbidden"}  # authorization check: never leak other tenants
        return {
            "ok": True,
            "order_id": row["order_id"],
            "status": row["status"],
            "delay_hours": row["delay_hours"],
            "eta": row["eta"],
        }


_ORDER_ID = re.compile(r"(?<!\d)(\d{4,6})(?!\d)")


def extract_order_id(order_id_column: Optional[str], messages: list[str]) -> Optional[str]:
    if order_id_column:
        return order_id_column
    for message in reversed(messages):
        match = _ORDER_ID.search(normalize(message))
        if match:
            return match.group(1)
    return None
