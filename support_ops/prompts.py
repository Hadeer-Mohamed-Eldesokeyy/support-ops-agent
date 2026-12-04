"""Prompt templates. Instructions are in English; customer replies follow the customer's language."""
from __future__ import annotations

import json

from .config import INTENTS


def analyzer_prompt(messages: list[str]) -> str:
    numbered = "\n".join(f"{i + 1}. {m}" for i, m in enumerate(messages))
    return f"""You are the analysis component of a customer support system.
The messages below are all from one customer, oldest first. They may be in Arabic (including
Egyptian dialect), English, or Arabizi (Arabic written with Latin letters and digits, like "3ayez" or "feen el order").

Return ONLY a JSON object with exactly these keys:
- "sentiment_scores": a list with one number per message, from -1 (very angry) to 1 (very happy)
- "intent": what the customer wants in the LAST message, one of {json.dumps(INTENTS)}
    order_status = asks where an order is or what its status is
    return_policy = returns, refunds, exchanges
    shipping_info = delivery time, fees, areas
    payment_methods = how to pay, cards, installments
    warranty = warranty or a product that stopped working
    complaint = a complaint about service/billing/staff that fits none of the above
    other = anything else (products, jobs, branches, small talk)
- "language": "ar", "en" or "arabizi" (language of the last message)
- "escalation_score": a number from 0 to 1 saying how urgently a human should take over
  (anger, repeated unresolved problem, explicit request for a manager or human = high)
- "human_requested": true if any message asks to talk to a person, a manager or a human agent, else false

Messages:
{numbered}
"""


def resolver_prompt(business_name: str, message: str, history: list[str], context: str) -> str:
    previous = "\n".join(f"- {m}" for m in history) if history else "(none)"
    return f"""You are a customer support assistant for {business_name}.
Answer the customer's LAST message using ONLY the CONTEXT below. Do not use outside knowledge
and do not invent numbers, dates or policies.
Reply in the customer's language: Arabic script for Arabic or Arabizi customers, English for English customers.
Keep the answer short and friendly (2-4 sentences).
If the CONTEXT does not contain the answer, set "answerable" to false.

Return ONLY a JSON object: {{"answer": "...", "answerable": true|false, "confidence": 0.0-1.0}}

CONTEXT:
{context}

EARLIER CUSTOMER MESSAGES:
{previous}

LAST CUSTOMER MESSAGE:
{message}
"""


def order_reply_prompt(business_name: str, message: str, language: str, tool_result: dict) -> str:
    return f"""You are a customer support assistant for {business_name}.
The customer asked about an order. Write a short, friendly reply based ONLY on this order data.
If the order is delayed, apologise. Do not invent anything that is not in the data.
Reply language: {"Arabic script" if language in ("ar", "arabizi") else "English"}.

ORDER DATA (JSON): {json.dumps(tool_result, ensure_ascii=False)}
CUSTOMER MESSAGE: {message}

Return ONLY a JSON object: {{"answer": "..."}}
"""
