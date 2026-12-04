"""Analyzer agent: Gemini reads the conversation and returns sentiment per message, intent, language,
escalation score and whether the customer asked for a person.

The reply is validated strictly: a malformed analysis raises LLMError, and the caller hands the
conversation to a human instead of guessing.
"""
from __future__ import annotations

from ..config import INTENTS, LANGUAGES
from ..llm import LLMError, as_bool
from ..models import Analysis, Conversation
from ..prompts import analyzer_prompt


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def sentiment_label(score: float) -> str:
    if score <= -0.6:
        return "very_negative"
    if score <= -0.2:
        return "negative"
    if score < 0.2:
        return "neutral"
    return "positive"


def analyze(conv: Conversation, llm) -> Analysis:
    data = llm.generate_json(analyzer_prompt(conv.messages))

    scores = data.get("sentiment_scores")
    if not isinstance(scores, list) or len(scores) != len(conv.messages):
        raise LLMError(f"analysis needs one sentiment score per message, got {scores!r}")
    intent, language = data.get("intent"), data.get("language")
    if intent not in INTENTS:
        raise LLMError(f"unknown intent {intent!r}")
    if language not in LANGUAGES:
        raise LLMError(f"unknown language {language!r}")
    try:
        sentiments = [_clamp(float(s), -1.0, 1.0) for s in scores]
        escalation = _clamp(float(data.get("escalation_score")), 0.0, 1.0)
    except (TypeError, ValueError) as exc:
        raise LLMError(f"non-numeric score in analysis: {exc}") from exc

    human_requested = as_bool(data.get("human_requested", False))
    trend = sentiments[-1] - sentiments[0] if len(sentiments) > 1 else 0.0
    if trend <= -0.3:  # the customer is getting angrier over the conversation
        escalation = min(1.0, escalation + 0.1)
    if human_requested:
        escalation = max(escalation, 0.7)

    return Analysis(
        sentiments=[round(s, 3) for s in sentiments],
        sentiment_label=sentiment_label(sentiments[-1]),
        sentiment_score=round(sentiments[-1], 3),
        trend=round(trend, 3),
        intent=intent,
        language=language,
        escalation_score=round(escalation, 3),
        human_requested=human_requested,
    )
