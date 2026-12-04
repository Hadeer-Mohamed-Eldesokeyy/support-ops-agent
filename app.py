"""Streamlit chat UI for Support Ops Agent: talk to the support assistant as a customer would."""
from __future__ import annotations

import re
import time
import uuid

import streamlit as st

from support_ops.agent import SupportAgent
from support_ops.config import load_config
from support_ops.llm import LLMError
from support_ops.models import Conversation

# The UI uses features added in Streamlit 1.67; say so clearly instead of crashing on an older install.
MIN_STREAMLIT = (1, 67)
if tuple(int(x) for x in st.__version__.split(".")[:2]) < MIN_STREAMLIT:
    st.error(f"This app needs Streamlit {'.'.join(map(str, MIN_STREAMLIT))} or newer, but this Python has "
             f"Streamlit {st.__version__}. Activate the project's environment, or run: "
             "pip install -r requirements.txt")
    st.stop()

st.set_page_config(
    page_title="Support Ops Agent",
    page_icon=":material/support_agent:",
    layout="centered",
)

BUSINESSES = {"biz_1": "Nile Electronics", "biz_2": "Cairo Fashion"}
LANGUAGES = {"ar": "Arabic", "en": "English", "arabizi": "Arabizi"}
HANDOFF_REASONS = {
    "human_requested": "customer asked for a person",
    "angry_customer": "customer is upset",
    "out_of_knowledge": "not covered by the policies",
    "complaint": "complaint needs a person",
    "order_not_found": "order number not found",
    "order_cancelled": "order was cancelled",
    "authorization_failed": "order belongs to another store",
    "tool_error": "order system unavailable",
    "low_confidence": "answer needs review",
    "system_error": "AI service unavailable",
}
SUGGESTIONS = {
    ":material/package_2: Where is order 1002?": "Where is my order 1002?",
    ":material/payments: Payment methods": "What payment methods do you accept?",
    ":material/local_shipping: Shipping to Cairo": "How long does shipping take to Cairo?",
    ":material/undo: ينفع أرجع المنتج؟": "هل ممكن أرجع المنتج بعد الشراء؟",
    ":material/verified_user: Warranty": "What does the warranty cover?",
}
USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/support_agent:"


@st.cache_resource(show_spinner="Loading the knowledge base...", max_entries=1)
def get_agent(api_key: str, model: str) -> SupportAgent:
    """Build the agent (Gemini client, policy index, orders DB) once per key + model, shared across sessions.
    Changing GEMINI_API_KEY or LLM_MODEL in .env builds a new one on the next rerun."""
    return SupportAgent(load_config(api_key=api_key, model=model))


def reset_chat() -> None:
    st.session_state.chat_messages = []
    st.session_state.customer_messages = []
    st.session_state.session_id = uuid.uuid4().hex[:10]
    st.session_state.pop("suggestion", None)  # un-select the suggestion chip used for the last chat


_ARABIC = re.compile("[\u0600-\u06ff]")
_LATIN = re.compile("[A-Za-z]")
RLE, PDF = "\u202b", "\u202c"  # Unicode right-to-left embedding / pop directional formatting
LRE = chr(0x202A)  # left-to-right embedding
_NUMBER_RUN = re.compile(r"\d+(?:[-/.:]\d+)+")  # dates, times, decimals: keep them left-to-right


def show_text(text: str) -> None:
    """Markdown that reads correctly in both directions: mostly-Arabic text is right-aligned and wrapped in
    right-to-left embedding marks, so punctuation and numbers land on the correct side."""
    arabic, latin = len(_ARABIC.findall(text)), len(_LATIN.findall(text))
    if arabic and arabic >= latin:
        text = _NUMBER_RUN.sub(lambda m: f"{LRE}{m.group(0)}{PDF}", text)  # else 2026-10-20 shows as 20-10-2026
        rtl = "\n".join(f"{RLE}{line}{PDF}" if line.strip() else line for line in text.split("\n"))
        st.markdown(rtl, text_alignment="right")
    else:
        st.markdown(text)


def label(value: str) -> str:
    return value.replace("_", " ").capitalize()


def render_reply(message: dict) -> None:
    """An assistant reply: the answer, outcome badges, and a collapsible trace of how it was produced."""
    show_text(message["content"])
    d = message.get("details")
    if not d:
        return
    analyzed = d.get("intent") is not None
    with st.container(horizontal=True, gap="small"):
        if d["handoff"]:
            reason = HANDOFF_REASONS.get(d["handoff_reason"], label(d["handoff_reason"] or "needs review"))
            st.badge(f"Handed to a human · {reason}", icon=":material/support_agent:", color="orange")
        else:
            st.badge("Resolved automatically", icon=":material/check_circle:", color="green")
        if analyzed:
            st.badge(label(d["intent"]), icon=":material/sell:", color="blue")
            st.badge(LANGUAGES.get(d["language"], d["language"]), icon=":material/translate:", color="gray")
        if d["tool_used"]:
            st.badge("Order lookup", icon=":material/package_2:", color="violet")

    with st.expander(f"Worked for {d['seconds']:.1f}s", type="compact"):
        with st.expander("Analyzed the message", type="step", expanded=True):
            if analyzed:
                st.caption(
                    f"Intent **{label(d['intent'])}** · language **{LANGUAGES.get(d['language'], d['language'])}** · "
                    f"sentiment **{label(d['sentiment'])}** ({d['sentiment_score']:+.2f}) · "
                    f"escalation **{d['escalation_score']:.2f}**"
                )
            else:
                st.caption("Gemini could not analyze this message.")
        if analyzed:
            step2 = "Checked the order system" if d["intent"] == "order_status" else "Searched the policies"
            with st.expander(step2, type="step", expanded=True):
                if d["sources"]:
                    st.caption("Sources: " + ", ".join(f"`{s}`" for s in d["sources"]))
                elif d["tool_used"]:
                    st.caption(f"Called `{d['tool_used']}` for the order in this conversation.")
                else:
                    st.caption("No matching policy or order information was used.")
                if not d["error"]:
                    st.caption(f"Confidence **{d['confidence']:.0%}**")
        if d["error"]:
            with st.expander("Handed to a human", type="step", expanded=True):
                st.caption(f"Error: {d['error']}")


if "chat_messages" not in st.session_state:
    reset_chat()


# ------------------------------------------------------------------ sidebar: settings
with st.sidebar:
    st.title("Support Ops", icon=":material/support_agent:")
    st.caption("Bilingual customer-support agent for Arabic and English.")

    business_id = st.selectbox(
        "Store", list(BUSINESSES), format_func=BUSINESSES.get, key="business", on_change=reset_chat,
        help="Each store has its own policies and orders. Switching starts a new conversation.",
    )
    with st.expander("Customer details", icon=":material/badge:"):
        customer_id = st.text_input("Customer ID", value="gui_customer")
        customer_email = st.text_input("Email", placeholder="optional")
        order_id = st.text_input("Order ID", placeholder="optional, e.g. 1002",
                                 help="Used for order-status questions when the message has no order number.")

    st.button("New conversation", icon=":material/add_comment:", width="stretch", on_click=reset_chat)
    engine_box = st.container()  # filled at the end, once the backend and this turn are done


# ------------------------------------------------------------------ backend
try:
    settings = load_config()
    agent = get_agent(settings.api_key, settings.model)
except LLMError as exc:
    st.error(str(exc), title="Gemini is not configured", icon=":material/key_off:")
    st.caption("Copy `.env.example` to `.env`, fill in GEMINI_API_KEY and LLM_MODEL, then reload the page.")
    st.stop()
except Exception as exc:
    st.error(f"Could not start the backend: {exc}", icon=":material/error:")
    st.stop()


# ------------------------------------------------------------------ main: chat
store = BUSINESSES[business_id]
st.title(f"{store} support", icon=":material/forum:")
st.caption("Ask in Arabic, Egyptian Arabic, English or Arabizi. Answers come from the store's policy "
           "documents and order system; anything else is handed to a human agent.")

for message in st.session_state.chat_messages:
    if message["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            show_text(message["content"])
    else:
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            render_reply(message)

prompt = st.chat_input("Write your question...", submit_mode="disable")

if not st.session_state.chat_messages:
    welcome = st.empty()
    with welcome.container():
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            st.markdown(f"Hi! I'm the support assistant for **{store}**. "
                        "Ask me about an order, returns, shipping, payments or warranty.")
        picked = st.pills("Try asking", list(SUGGESTIONS), label_visibility="collapsed", key="suggestion")
    if picked and not prompt:
        prompt = SUGGESTIONS[picked]
    if prompt:
        welcome.empty()  # hide the welcome before the first reply renders

if prompt:
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    st.session_state.customer_messages.append(prompt)
    with st.chat_message("user", avatar=USER_AVATAR):
        show_text(prompt)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        started = time.perf_counter()
        conversation = Conversation(
            conversation_id=f"GUI-{st.session_state.session_id}",
            business_id=business_id,
            customer_id=customer_id.strip() or "gui_customer",
            customer_email=customer_email.strip(),
            messages=list(st.session_state.customer_messages),
            order_id=order_id.strip() or None,
        )
        live = st.empty()
        with live.container():
            with st.status(":shimmer[Thinking]", type="compact"):
                turn = agent.respond(conversation)  # never raises: failures become a human handoff
        live.empty()

        a, r = turn.analysis, turn.resolution
        reply = {
            "role": "assistant",
            "content": r.reply_text,
            "details": {
                "seconds": time.perf_counter() - started,
                "intent": a.intent if a else None,
                "language": a.language if a else None,
                "sentiment": a.sentiment_label if a else None,
                "sentiment_score": a.sentiment_score if a else None,
                "escalation_score": a.escalation_score if a else None,
                "confidence": r.confidence,
                "handoff": r.handoff,
                "handoff_reason": r.handoff_reason,
                "tool_used": r.tool_used,
                "sources": r.sources,
                "error": turn.error,
            },
        }
        render_reply(reply)
        st.session_state.chat_messages.append(reply)


# ------------------------------------------------------------------ sidebar: engine status
with engine_box:
    st.space("small")
    st.caption("Engine")
    with st.container(horizontal=True, gap="small"):
        st.badge("Gemini", icon=":material/neurology:", color="violet")
        st.badge(f"{agent.kb_chunks} policy chunks", icon=":material/menu_book:", color="blue")
        count = len(st.session_state.customer_messages)
        st.badge(f"{count} message{'' if count == 1 else 's'}", icon=":material/chat:", color="gray")
    st.caption(f"Model: `{agent.cfg.model}`")
    if agent.kb_warnings:
        with st.expander(f"Knowledge base warnings ({len(agent.kb_warnings)})", icon=":material/warning:"):
            for warning in agent.kb_warnings:
                st.caption(warning)
    st.caption("Demo data only: orders and policies are simulated, and the orders database is read-only.")
