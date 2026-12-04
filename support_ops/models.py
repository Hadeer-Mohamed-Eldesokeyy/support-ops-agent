"""Plain dataclasses passed between the agents."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Conversation:
    conversation_id: str
    business_id: str
    customer_id: str
    customer_email: str
    messages: list[str]  # customer messages, oldest first
    order_id: Optional[str] = None


@dataclass
class Analysis:
    sentiments: list[float]  # one score per message, -1 (angry) .. 1 (happy)
    sentiment_label: str
    sentiment_score: float  # score of the last message
    trend: float  # last score minus first score
    intent: str
    language: str  # ar | en | arabizi
    escalation_score: float  # 0 .. 1
    human_requested: bool


@dataclass
class Resolution:
    reply_text: str
    confidence: float
    handoff: bool
    handoff_reason: Optional[str]
    sources: list[str]
    tool_used: Optional[str]
    draft_reply: Optional[str]  # what we would have answered (shown to the human agent)
