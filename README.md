# Support Ops Agent

A bilingual (Arabic and English) customer-support chat assistant built with Streamlit. A customer asks a question; the agent detects the language, intent, sentiment and escalation risk, then either answers from the store's policy documents (retrieval-augmented), looks up the order in the order system, or hands the conversation to a human agent with the reason.

It is powered by Google Gemini. All data is simulated for two demo stores.

![Chat with an order answer in English and a policy answer in Arabic](docs/screenshots/02-chat-order-and-arabic.png)

## Screenshots

All screenshots are from real runs of the app with Gemini (`gemini-3.5-flash-lite`).

| Welcome screen | Dark theme: answer in Arabic, then a handoff |
|---|---|
| ![Welcome screen with suggested questions](docs/screenshots/01-welcome.png) | ![Dark theme: Arabizi order question answered in Arabic, then a request about another store's order handed to a human](docs/screenshots/03-dark-handoff.png) |
| Suggested questions in English and Arabic; the sidebar shows the store, customer details and the Gemini model. | An Arabizi question (`feen el order bta3i 2001?`) is answered in Arabic from the order system. Asking about order 1002, which belongs to the other store, is blocked and handed to a human. |

The main screenshot above shows an English order-status answer (order lookup tool) and an Arabic return-policy answer built from the store's policy documents, with the step-by-step trace expanded.

## Features

- Arabic, Egyptian Arabic, English and Arabizi (Arabic written in Latin letters) messages; Arabic replies display right-to-left.
- Gemini analysis of each conversation: language, intent, per-message sentiment, escalation score, and whether the customer asked for a person. Replies are validated strictly; nothing is guessed.
- Retrieval-augmented answers from each store's PDF and Markdown policy documents (TF-IDF), filtered by store so one store never sees another's documents.
- Order-status lookup through a read-only SQLite database, with a store-ownership check.
- Human handoff when the customer is upset, asks for a person, the question is not covered, the order cannot be found or belongs to another store, the order system is down, confidence is low, or Gemini itself fails (rate limit, network, malformed reply).
- Gemini client with retries and backoff, rate-limit spacing, and JSON parsing.
- Chat UI with suggested questions, outcome badges, and a step-by-step trace of how each answer was produced. Light and dark themes.

## How it works

```text
customer message
      │
      ▼
 Analyzer ──── language · intent · sentiment · escalation        (Gemini)
      │
      ▼
 Resolver ──┬─ order question  → get_order_status(order, store)  (SQLite, ownership check)
            ├─ policy question → search the store's policies     (TF-IDF retrieval → Gemini answer)
            └─ anything else   → hand off to a human
      │
      ▼
 handoff decision ── upset customer, asked for a person, not covered, order problems, low confidence

 any Gemini failure ── apology + handoff to a human ("system_error")
```

## Project structure

```text
support-ops-agent/
├── app.py                     # Streamlit chat app
├── .streamlit/config.toml     # Theme (light + dark)
├── requirements.txt
├── .env.example               # Environment-variable template
├── docs/screenshots/          # README images
├── data/
│   ├── orders.db              # SQLite demo orders
│   └── kb/
│       ├── biz_1/             # Nile Electronics policies (PDF + Markdown)
│       └── biz_2/             # Cairo Fashion policies
├── support_ops/
│   ├── agent.py               # SupportAgent: analyze → resolve, Gemini failures → handoff
│   ├── agents/
│   │   ├── analyzer.py        # language, intent, sentiment, escalation
│   │   └── resolver.py        # order tool / retrieval / handoff decision
│   ├── config.py              # settings loaded from .env
│   ├── data_sources.py        # policy files and orders database
│   ├── llm.py                 # Gemini client: retries, throttling, JSON parsing
│   ├── models.py              # shared data classes
│   ├── prompts.py             # Gemini prompts
│   ├── retriever.py           # TF-IDF retrieval, filtered by store
│   └── text.py                # Arabic text normalisation
└── tests/
    └── test_agent.py
```

## Installation

With conda:

```bash
conda create -n support-ops python=3.11 -y
conda activate support-ops
pip install -r requirements.txt
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

Or with a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate       # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Gemini

The app needs a Gemini API key. Set these in `.env`:

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Google AI Studio API key |
| `LLM_MODEL` | A Gemini model ID available to your project |
| `LLM_MIN_INTERVAL` | Seconds between calls; try `4` if you hit rate limits (HTTP 429) |

Never commit `.env`; it is already in `.gitignore`.

## Run

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501). In the sidebar:

- **Store:** Nile Electronics or Cairo Fashion. Switching store starts a new conversation.
- **Customer details:** optional customer ID, email, and an order ID for order questions.
- **New conversation:** clears the chat.

Try: `Where is my order 1002?`, `What payment methods do you accept?`, `هل ممكن أرجع المنتج بعد الشراء؟`, `feen el order bta3i 1003?`, or `I want to talk to a manager`.

Demo orders: `1001`–`1010` belong to Nile Electronics and `2001`–`2002` to Cairo Fashion (asking one store about the other's order is blocked).

## Tests

```bash
python -m pytest -q
```

![All 31 tests passing](docs/screenshots/04-tests.png)

The tests replace Gemini with a scripted fake, so they run offline, for free. They cover the Gemini client (retries, throttling, JSON parsing), strict validation of Gemini's analysis, store isolation in retrieval, the order-ownership check, every handoff path, and failures of Gemini, the orders database and a policy file.

## Limitations

- All conversations, orders and policies are simulated.
- TF-IDF retrieval is lexical; multilingual embeddings would match paraphrases better.
- The orders database is a local demo; a real deployment would call an authenticated order API.
- The Streamlit app is a prototype with no authentication or persistent chat history.
