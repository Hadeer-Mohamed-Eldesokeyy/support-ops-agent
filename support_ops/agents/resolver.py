"""Resolver agent: decides how to answer one conversation, with Gemini writing every reply.

Router (on the analyzed intent):
    order_status    -> tool call: get_order_status(order_id, business_id)   [with authorization check]
    policy topics   -> RAG: retrieve this store's policy chunks, then Gemini writes a grounded answer
    other/complaint -> nothing to answer from, hand off

Handoff reasons (first match wins):
    authorization_failed, tool_error, human_requested, angry_customer, order_cancelled,
    order_not_found, complaint, out_of_knowledge, low_confidence

Gemini errors are not caught here: SupportAgent turns them into a "system_error" handoff.
"""
from __future__ import annotations

from typing import Callable, Optional

from ..config import Config, KB_TOPICS
from ..data_sources import OrdersDB, extract_order_id
from ..llm import LLMError, as_bool
from ..models import Analysis, Conversation, Resolution
from ..prompts import order_reply_prompt, resolver_prompt
from ..retriever import Retriever

BUSINESS_NAMES = {"biz_1": "Nile Electronics", "biz_2": "Cairo Fashion"}

HANDOFF_TEXT = {
    "en": {
        "default": "I'm sorry for the trouble. I've passed your case to a human agent who will contact you shortly.",
        "out_of_knowledge": "I don't have this information, so I've passed your question to a human agent who will get back to you.",
        "system_error": "Sorry, I can't answer right now. I've passed your message to a human agent who will contact you shortly.",
    },
    "ar": {
        "default": "نعتذر عن الإزعاج. تم تحويل حالتك إلى أحد موظفي الدعم وسيتواصل معك قريبًا.",
        "out_of_knowledge": "ليس لدي هذه المعلومة حاليًا، لذلك تم تحويل سؤالك إلى أحد موظفي الدعم وسيرد عليك قريبًا.",
        "system_error": "عذرًا، لا أستطيع الرد الآن. تم تحويل رسالتك إلى أحد موظفي الدعم وسيتواصل معك قريبًا.",
    },
}
ASK_ORDER_ID = {
    "en": "Could you please send me your order number so I can check it?",
    "ar": "من فضلك أرسل لي رقم الطلب حتى أتمكن من متابعته.",
}


class Resolver:
    def __init__(self, cfg: Config, retriever: Retriever, orders: OrdersDB, llm,
                 warn: Optional[Callable[[str], None]] = None):
        self.cfg, self.retriever, self.orders, self.llm = cfg, retriever, orders, llm
        self.warn = warn or (lambda msg: None)

    # ------------------------------------------------------------ public
    def resolve(self, conv: Conversation, analysis: Analysis) -> Resolution:
        lang = "en" if analysis.language == "en" else "ar"
        draft, confidence, sources, tool_used, reason = None, 0.0, [], None, None

        if analysis.intent == "order_status":
            draft, confidence, tool_used, reason = self._answer_order(conv, analysis, lang)
        elif analysis.intent in KB_TOPICS:
            draft, confidence, sources, reason = self._answer_policy(conv, analysis)
        else:
            reason = "out_of_knowledge" if analysis.intent == "other" else "complaint"

        handoff_reason = self._pick_handoff_reason(analysis, reason, confidence, draft)
        if handoff_reason:
            key = "out_of_knowledge" if handoff_reason == "out_of_knowledge" else "default"
            reply = HANDOFF_TEXT[lang][key]
        else:
            reply = draft
        return Resolution(
            reply_text=reply,
            confidence=round(confidence, 3),
            handoff=handoff_reason is not None,
            handoff_reason=handoff_reason,
            sources=sources,
            tool_used=tool_used,
            draft_reply=draft,
        )

    # ------------------------------------------------------------ order tool
    def _answer_order(self, conv, analysis, lang):
        order_id = extract_order_id(conv.order_id, conv.messages)
        if not order_id:
            return ASK_ORDER_ID[lang], 0.6, None, None
        try:
            result = self.orders.get_order_status(order_id, conv.business_id)
        except Exception as exc:  # database down, etc.
            self.warn(f"tool error for {conv.conversation_id}: {exc}")
            return None, 0.0, "get_order_status", "tool_error"
        if not result["ok"]:
            reason = "authorization_failed" if result["error"] == "forbidden" else "order_not_found"
            return None, 0.0, "get_order_status", reason

        data = self.llm.generate_json(order_reply_prompt(
            BUSINESS_NAMES.get(conv.business_id, conv.business_id), conv.messages[-1], analysis.language, result))
        reply = str(data.get("answer") or "").strip()
        if not reply:
            raise LLMError("Gemini returned an empty order reply")
        reason = "order_cancelled" if result["status"] == "cancelled" else None  # a person explains cancellations
        return reply, 0.9, "get_order_status", reason

    # ------------------------------------------------------------ RAG
    def _answer_policy(self, conv, analysis):
        hits = self.retriever.search(
            conv.messages[-1], conv.business_id, analysis.language, topic=analysis.intent, top_k=self.cfg.top_k
        )
        if not hits:
            return None, 0.0, [], "out_of_knowledge"
        sources = [h.chunk.source for h in hits]
        top = hits[0]
        retrieval_conf = min(1.0, 0.35 + 1.2 * top.similarity + (0.15 if top.chunk.topic == analysis.intent else 0.0))

        context = "\n".join(f"[{h.chunk.source}] {h.chunk.text}" for h in hits)
        data = self.llm.generate_json(resolver_prompt(
            BUSINESS_NAMES.get(conv.business_id, conv.business_id), conv.messages[-1], conv.messages[:-1], context))
        if not as_bool(data.get("answerable", False)):
            return None, 0.0, sources, "out_of_knowledge"
        answer = str(data.get("answer") or "").strip()
        if not answer:
            raise LLMError("Gemini marked the question answerable but returned no answer")
        try:
            llm_conf = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
        except (TypeError, ValueError):
            llm_conf = 0.5
        return answer, 0.5 * llm_conf + 0.5 * retrieval_conf, sources, None

    # ------------------------------------------------------------ handoff
    def _pick_handoff_reason(self, analysis, reason, confidence, draft) -> Optional[str]:
        if reason in ("authorization_failed", "tool_error"):
            return reason
        if analysis.human_requested:
            return "human_requested"
        if analysis.escalation_score >= self.cfg.escalation_threshold:
            return "angry_customer"
        if reason in ("order_cancelled", "order_not_found", "out_of_knowledge", "complaint"):
            return reason
        if draft is None:  # nothing to send to the customer: never mark it as resolved
            return "low_confidence"
        if confidence < self.cfg.confidence_threshold:
            return "low_confidence"
        return None
