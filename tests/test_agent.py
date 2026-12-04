"""Tests for the support agent behind the chat app.

Gemini is replaced by FakeGemini, so the tests are fast, free and deterministic.
"""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from support_ops.agent import SupportAgent  # noqa: E402
from support_ops.agents.analyzer import analyze, sentiment_label  # noqa: E402
from support_ops.config import load_config  # noqa: E402
from support_ops.data_sources import OrdersDB, extract_order_id, load_kb  # noqa: E402
from support_ops.llm import LLMClient, LLMError, as_bool, build_llm, parse_json  # noqa: E402
from support_ops.models import Conversation  # noqa: E402
from support_ops.retriever import Retriever  # noqa: E402

KB_DIR = ROOT / "data" / "kb"


# ------------------------------------------------------------ a scripted stand-in for Gemini
class FakeGemini:
    """Answers each prompt type with a fixed reply; set a field to an Exception to simulate a failure."""

    def __init__(self, intent="other", language="en", sentiments=None, escalation=0.1, human=False,
                 answerable=True, answer="Here is the answer from the policy.", analysis=None, fail_on=()):
        self.analysis = analysis or {
            "intent": intent, "language": language, "escalation_score": escalation,
            "human_requested": human, "sentiment_scores": sentiments,
        }
        self.answerable, self.answer, self.fail_on = answerable, answer, set(fail_on)
        self.prompts = []

    def generate_json(self, prompt):
        self.prompts.append(prompt)
        kind = ("analysis" if "analysis component" in prompt else
                "order" if "ORDER DATA" in prompt else "policy")
        if kind in self.fail_on:
            raise LLMError(f"simulated Gemini failure ({kind})")
        if kind == "analysis":
            data = dict(self.analysis)
            if data.get("sentiment_scores") is None:  # one neutral score per customer message
                count = prompt.split("Messages:")[1].strip().count("\n") + 1
                data["sentiment_scores"] = [0.0] * count
            return data
        if kind == "order":
            order = json.loads(prompt.split("ORDER DATA (JSON): ")[1].split("\n")[0])
            return {"answer": f"Order {order['order_id']} is {order['status']}, ETA {order['eta']}."}
        return {"answer": self.answer, "answerable": self.answerable, "confidence": 0.9}


@pytest.fixture(scope="module")
def retriever():
    return Retriever(load_kb(KB_DIR))


def chat(messages, llm, retriever, business_id="biz_1", order_id=None, orders=None):
    agent = SupportAgent(load_config(api_key="x", model="m"), llm=llm, retriever=retriever,
                         orders=orders or OrdersDB(ROOT / "data" / "orders.db"))
    return agent.respond(Conversation("T1", business_id, "c1", "", list(messages), order_id))


# ------------------------------------------------------------ Gemini client
def test_parse_json_handles_code_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(LLMError):
        parse_json("no json here")


def test_as_bool_reads_string_booleans():
    assert as_bool("true") and as_bool(True) and not as_bool("false") and not as_bool(None)


class _Response:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = None


class _FlakyClient:
    """Fails twice (like a 429), then answers."""
    def __init__(self):
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, **kwargs):
        self.calls += 1
        if self.calls < 3:
            raise RuntimeError("429 rate limit")
        return _Response('{"ok": true}')


def test_llm_client_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    flaky = _FlakyClient()
    client = LLMClient(load_config(model="test-model", api_key="x"), client=flaky)
    assert client.generate_json("hi") == {"ok": True}
    assert flaky.calls == 3 and client.usage["failed_calls"] == 2


def test_llm_client_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)

    class Dead:
        def __init__(self): self.models = self
        def generate_content(self, **kw): raise RuntimeError("down")

    with pytest.raises(LLMError):
        LLMClient(load_config(model="m", api_key="x"), client=Dead()).generate("hi")


def test_llm_throttle_spaces_calls(monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    class Ok:
        def __init__(self): self.models = self
        def generate_content(self, **kw): return _Response('{"ok": true}')

    client = LLMClient(load_config(model="m", api_key="x", llm_min_interval=4.0), client=Ok())
    client.generate("a"); client.generate("b")
    assert len(sleeps) == 1 and sleeps[0] > 3  # the second call had to wait


def test_missing_key_fails_fast():
    with pytest.raises(LLMError):
        build_llm(load_config(api_key="", model=""))


# ------------------------------------------------------------ analyzer
def test_analyzer_reads_and_clamps_gemini_output():
    llm = FakeGemini(analysis={"intent": "complaint", "language": "ar", "escalation_score": 3,
                               "human_requested": "false", "sentiment_scores": [0.5, -7]})
    a = analyze(Conversation("A", "biz_1", "c", "", ["تمام", "زفت"]), llm)
    assert a.intent == "complaint" and a.language == "ar" and not a.human_requested
    assert a.sentiments == [0.5, -1.0] and a.escalation_score == 1.0 and a.sentiment_label == "very_negative"


def test_asking_for_a_person_raises_escalation():
    a = analyze(Conversation("A", "biz_1", "c", "", ["manager please"]), FakeGemini(escalation=0.1, human=True))
    assert a.human_requested and a.escalation_score >= 0.7


@pytest.mark.parametrize("bad", [
    {"intent": "weather", "language": "en", "escalation_score": 0, "sentiment_scores": [0]},
    {"intent": "other", "language": "fr", "escalation_score": 0, "sentiment_scores": [0]},
    {"intent": "other", "language": "en", "escalation_score": 0, "sentiment_scores": [0, 0]},
    {"intent": "other", "language": "en", "escalation_score": "high", "sentiment_scores": [0]},
])
def test_analyzer_rejects_malformed_replies(bad):
    with pytest.raises(LLMError):
        analyze(Conversation("A", "biz_1", "c", "", ["hi"]), FakeGemini(analysis=bad))


def test_sentiment_labels():
    assert [sentiment_label(x) for x in (-0.8, -0.3, 0.0, 0.5)] == ["very_negative", "negative", "neutral", "positive"]


# ------------------------------------------------------------ knowledge base / orders
def test_kb_loads_pdf_and_markdown_and_isolates_stores(retriever):
    assert {c.source.split("#")[0].rsplit(".", 1)[1] for c in retriever.chunks} == {"pdf", "md"}
    b1 = retriever.search("how many days to return an item", "biz_1", "en", topic="return_policy")
    b2 = retriever.search("how many days to return an item", "biz_2", "en", topic="return_policy")
    assert "14 days" in b1[0].chunk.text and "7 days" in b2[0].chunk.text
    assert all(h.chunk.business_id == "biz_2" for h in b2)


def test_corrupted_kb_file_is_skipped_not_fatal(tmp_path):
    (tmp_path / "biz_9").mkdir()
    (tmp_path / "biz_9" / "return_policy_en.pdf").write_bytes(b"this is not a real pdf")
    (tmp_path / "biz_9" / "shipping_info_en.md").write_text("# Shipping\nWe ship in 2 days.", encoding="utf-8")
    errors = []
    chunks = load_kb(tmp_path, on_error=errors.append)
    assert len(chunks) == 1 and any("return_policy_en.pdf" in e for e in errors)


def test_order_id_extraction():
    assert extract_order_id(None, ["where is order ١٠٠٢?"]) == "1002"  # Arabic digits
    assert extract_order_id("2001", ["hi"]) == "2001"
    assert extract_order_id(None, ["no number here"]) is None


# ------------------------------------------------------------ end-to-end conversations
def test_policy_question_is_answered_from_the_store_policies(retriever):
    llm = FakeGemini(intent="payment_methods")
    turn = chat(["What payment methods do you accept?"], llm, retriever)
    r = turn.resolution
    assert not r.handoff and r.reply_text == llm.answer
    assert r.sources and all("payment_methods" in s for s in r.sources)
    assert "Visa" in llm.prompts[-1]  # the policy text was given to Gemini as context


def test_order_status_uses_the_tool(retriever):
    r = chat(["where is my order 1002?"], FakeGemini(intent="order_status"), retriever).resolution
    assert r.tool_used == "get_order_status" and not r.handoff and "1002 is in_transit" in r.reply_text


def test_order_id_from_sidebar_is_used(retriever):
    r = chat(["where is my order?"], FakeGemini(intent="order_status"), retriever, order_id="1003").resolution
    assert "1003" in r.reply_text


def test_missing_order_number_is_requested(retriever):
    r = chat(["where is my order?"], FakeGemini(intent="order_status"), retriever).resolution
    assert not r.handoff and "order number" in r.reply_text


def test_other_stores_order_is_blocked(retriever):
    r = chat(["فين الأوردر رقم 1002؟"], FakeGemini(intent="order_status", language="ar"), retriever,
             business_id="biz_2").resolution  # order 1002 belongs to biz_1
    assert r.handoff_reason == "authorization_failed"
    assert "1002" not in r.reply_text and r.draft_reply is None


def test_unknown_order_is_handed_off(retriever):
    r = chat(["where is order 9999"], FakeGemini(intent="order_status"), retriever).resolution
    assert r.handoff_reason == "order_not_found"


def test_cancelled_order_goes_to_a_person_with_a_draft(retriever):
    r = chat(["what about order 1008"], FakeGemini(intent="order_status"), retriever).resolution
    assert r.handoff_reason == "order_cancelled" and "cancelled" in r.draft_reply


def test_orders_database_outage_hands_off(retriever):
    class DownDB(OrdersDB):
        def get_order_status(self, order_id, business_id):
            raise sqlite3.OperationalError("database is locked")

    r = chat(["where is my order 1002?"], FakeGemini(intent="order_status"), retriever,
             orders=DownDB(ROOT / "data" / "orders.db")).resolution
    assert r.handoff_reason == "tool_error"


def test_angry_customer_is_escalated_with_a_draft(retriever):
    llm = FakeGemini(intent="order_status", sentiments=[-0.3, -0.9], escalation=0.8)
    r = chat(["Order 1009 is late", "Nobody answers me, this is unacceptable!!"], llm, retriever).resolution
    assert r.handoff_reason == "angry_customer" and r.draft_reply  # the human sees what the AI would have said


def test_request_for_a_person_is_honoured(retriever):
    r = chat(["I want to talk to a manager"], FakeGemini(intent="complaint", human=True), retriever).resolution
    assert r.handoff_reason == "human_requested"


def test_question_outside_the_policies_is_not_answered(retriever):
    r = chat(["Do you sell iPhone 17 in Dubai?"], FakeGemini(intent="other"), retriever).resolution
    assert r.handoff_reason == "out_of_knowledge" and not r.sources


def test_gemini_saying_unanswerable_hands_off(retriever):
    llm = FakeGemini(intent="warranty", answerable="false")  # string "false" must count as false
    r = chat(["does the warranty cover my cat?"], llm, retriever).resolution
    assert r.handoff_reason == "out_of_knowledge"


@pytest.mark.parametrize("failing_step", ["analysis", "policy"])
def test_gemini_failure_hands_off_as_system_error(retriever, failing_step):
    turn = chat(["What payment methods do you accept?"],
                FakeGemini(intent="payment_methods", fail_on=[failing_step]), retriever)
    assert turn.resolution.handoff_reason == "system_error" and "simulated" in turn.error
    assert (turn.analysis is None) == (failing_step == "analysis")


def test_system_error_reply_follows_the_customer_language(retriever):
    turn = chat(["هل ممكن أرجع المنتج؟"], FakeGemini(fail_on=["analysis"]), retriever)
    assert "عذر" in turn.resolution.reply_text  # Arabic apology, even without an analysis
