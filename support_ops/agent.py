"""SupportAgent: the one entry point the chat app uses.

    analyze (Gemini) -> resolve (order tool or policy retrieval, Gemini writes the reply) -> handoff decision

If Gemini fails at any step (rate limit, network, malformed reply), the customer gets a short apology and
the conversation is handed to a human with the reason "system_error". Nothing is guessed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .agents.analyzer import analyze
from .agents.resolver import HANDOFF_TEXT, Resolver
from .config import Config
from .data_sources import OrdersDB, load_kb
from .llm import build_llm
from .models import Analysis, Conversation, Resolution
from .retriever import Retriever
from .text import has_arabic

log = logging.getLogger("support_ops")


@dataclass
class Turn:
    analysis: Optional[Analysis]  # None when the analysis step itself failed
    resolution: Resolution
    error: Optional[str] = None  # what went wrong, for the logs / trace


class SupportAgent:
    def __init__(self, cfg: Config, llm=None, orders: Optional[OrdersDB] = None,
                 retriever: Optional[Retriever] = None):
        self.cfg = cfg
        self.llm = llm if llm is not None else build_llm(cfg)
        self.kb_warnings: list[str] = []
        if retriever is None:
            chunks = load_kb(cfg.kb_dir, on_error=self.kb_warnings.append)
            retriever = Retriever(chunks)
        self.kb_chunks = len(retriever.chunks)
        self.resolver = Resolver(cfg, retriever, orders or OrdersDB(cfg.orders_db), self.llm, warn=log.warning)

    def respond(self, conv: Conversation) -> Turn:
        analysis = None
        try:
            analysis = analyze(conv, self.llm)
            return Turn(analysis, self.resolver.resolve(conv, analysis))
        except Exception as exc:  # Gemini (or anything unexpected) failed: hand over to a person
            log.warning("handing %s to a human after an error: %s", conv.conversation_id, exc)
            if analysis is not None:
                lang = "en" if analysis.language == "en" else "ar"
            else:
                lang = "ar" if has_arabic(conv.messages[-1]) else "en"
            return Turn(analysis, Resolution(
                reply_text=HANDOFF_TEXT[lang]["system_error"], confidence=0.0, handoff=True,
                handoff_reason="system_error", sources=[], tool_used=None, draft_reply=None,
            ), error=str(exc))
