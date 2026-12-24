# LangGraph Unfolded

A hands-on tutorial series for learning **LangGraph** — from basic graph workflows to a production-style **agentic chatbot** with tools, RAG, persistence, streaming UI, observability, and human-in-the-loop (HITL).

Built with:

- [LangGraph](https://langchain-ai.github.io/langgraph/) — agent/workflow orchestration
- [LangChain](https://python.langchain.com/) + Google Gemini
- [Streamlit](https://streamlit.io/) — chatbot UI
- SQLite checkpointer + FAISS for persistence and RAG

---

## What you’ll learn

| # | Concept | Covered in |
|---|---------|------------|
| 1 | Simple chatbot workflow | Notebooks + `chatbot_workflow.ipynb` |
| 2 | Persistence with `MemorySaver` | `9_persistence.ipynb`, early chatbot apps |
| 3 | Message history in Streamlit `session_state` | `agentic_chatbot/frontend/` |
| 4 | Streaming responses | `app_chat_history_*.py` |
| 5 | Resume / multi-turn chat (thread IDs) | Checkpointer + Streamlit sidebar |
| 6 | Chatbot UI | Streamlit frontends |
| 7 | Database integration (`SqliteSaver`) | `agentic_chatbot_db_backend.py` |
| 8 | Observability (LangSmith) | `.env` LangSmith vars |
| 9 | Tools in LangGraph | Search, stocks, RAG, purchase |
| 10 | RAG on PDFs | FAISS + `rag_tool` + PDF upload |
| 11 | HITL (human-in-the-loop) | `purchase_stock` + Approve/Reject UI |

Supporting graph pattern notebooks (before the chatbot):

| Notebook | Pattern |
|----------|---------|
| `1_sequential_workflow_nollm.ipynb` | Sequential nodes (no LLM) |
| `2_QA_llm_workflow.ipynb` | Simple Q&A with an LLM |
| `3_prompt_chaining_workflow copy.ipynb` | Prompt chaining |
| `4_parallel_workflow_nonllm.ipynb` | Parallel fan-out / fan-in |
| `5_parallel_workflow_llm.ipynb` | Parallel + LLM |
| `6_conditional_workflow_nonllm.ipynb` | Conditional routing |
| `7_conditional_workflow_llm.ipynb` | Conditional + LLM |
| `8_iterative_workflow_llm.ipynb` | Iterative / loop workflows |
| `9_persistence.ipynb` | Checkpoints & state history |
| `chatbot_workflow.ipynb` | Capstone notebook: tools, RAG, HITL |

---

## Project structure

```text
langgraph-unfolded/
├── 1_…9_*.ipynb                 # Learning notebooks (graph patterns → persistence)
├── chatbot_workflow.ipynb       # End-to-end chatbot concepts in a notebook
├── Attention_is_all_you_need.pdf # Sample PDF for RAG demos
├── requirements.txt
├── .env                         # API keys (not committed)
├── agentic_chatbot/
│   ├── backend/
│   │   ├── agentic_chatbot_backend.py      # In-memory / simpler backend
│   │   ├── agentic_chatbot_db_backend.py   # Full backend (SQLite + tools + RAG + HITL)
│   │   ├── chatbot.db                     # Conversation checkpoints (local)
│   │   └── faiss_db/                      # Vector index (created after PDF upload)
│   └── frontend/
│       ├── app.py                         # Minimal Streamlit app
│       ├── app_chat_history_ram.py        # Threads in session (MemorySaver-style UX)
│       └── app_chat_history_db.py         # Full UI (DB threads, PDF, streaming, HITL)
└── README.md
```

---

## Prerequisites

- Python **3.12+** recommended
- API keys:
  - **Google AI** (`GOOGLE_API_KEY`) — Gemini chat + embeddings
  - **Tavily** (`TAVILY_API_KEY`) — web search tool
  - **Alpha Vantage** (`ALPHA_VANTAGE_API_KEY`) — stock price / purchase demo
  - **LangSmith** (optional) — tracing / observability

---

## Setup

### 1. Clone and create a virtualenv

```bash
git clone <your-repo-url>
cd langgraph-unfolded

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Pinned packages include LangGraph, Gemini, Streamlit, SQLite checkpointer, Tavily, FAISS, pypdf, and related LangChain libs.

### 3. Configure environment variables

Create a `.env` in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key

# Optional — LangSmith observability
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=agentic-chatbot
```

`.env` is gitignored. Never commit secrets.

### 4. Jupyter notebooks

```bash
source .venv/bin/activate
jupyter notebook
# or: jupyter lab
```

Open notebooks `1_…` → `9_…`, then `chatbot_workflow.ipynb`.

---

## Run the agentic chatbot (Streamlit)

From the frontend folder (recommended so imports resolve cleanly):

```bash
cd agentic_chatbot/frontend
streamlit run app_chat_history_db.py
```

### App variants

| App | Description |
|-----|-------------|
| `app_chat_history_db.py` | **Main app** — SQLite persistence, ChatGPT-style threads, streaming, PDF RAG, HITL |
| `app_chat_history_ram.py` | Thread list in Streamlit session only (lost on refresh) |
| `app.py` | Minimal chat UI |

---

## Agentic chatbot features

### Conversations (ChatGPT-style)

- **New chat** starts a blank thread (not listed until the first message)
- Sidebar shows **titles** from the first user message
- Threads ordered by **most recent activity**
- Active chat highlighted
- History survives refresh via **SQLite** (`SqliteSaver`)

### Streaming

- Token streaming from the LLM
- Tool calls shown as pills (e.g. `rag_tool`, `tavily_search`, `purchase_stock`)
- Tool results available in expanders

### Tools

| Tool | Purpose |
|------|---------|
| Tavily search | Real-time web search |
| `get_stock_price` | Latest quote via Alpha Vantage |
| `rag_tool` | Retrieve chunks from uploaded PDFs |
| `purchase_stock` | Simulated buy — **requires HITL approval** |

### RAG (PDF only)

1. Attach a **PDF** from the chat composer (`+` / file attach)
2. Backend loads → splits → embeds (Gemini) → stores in **FAISS**
3. Ask questions; the agent uses `rag_tool` when document context is needed

Sample file in the repo: `Attention_is_all_you_need.pdf`.

### HITL (Cursor-style approval)

For risky actions (`purchase_stock`):

1. Agent proposes the tool call
2. Graph **interrupts** and waits
3. UI shows a **Waiting for approval** card
4. User clicks **Approve** or **Reject**
5. Graph resumes with `Command(resume=...)` and finishes the reply

Try: *“Buy 5 shares of AAPL”*

### Observability (LangSmith)

With LangSmith env vars set, runs are traced automatically (LLM calls, tools, graph steps). Open your project in [LangSmith](https://smith.langchain.com/) to inspect traces.

---

## Architecture (high level)

```text
┌─────────────────────────────┐
│  Streamlit UI               │
│  - chat + streaming         │
│  - thread sidebar           │
│  - PDF upload               │
│  - HITL Approve / Reject    │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  LangGraph StateGraph       │
│  START → chat_node ⇄ tools  │
│  checkpointer: SqliteSaver  │
└──────────────┬──────────────┘
               │
     ┌─────────┴─────────┐
     ▼                   ▼
 Gemini (chat)      Tools / RAG / HITL
 Embeddings         FAISS · Tavily · Alpha Vantage
```

State is a message list with `add_messages`. Tools are bound with `llm.bind_tools` and executed via `ToolNode` + `tools_condition`.

---

## Suggested learning path

1. Run **sequential / Q&A / chaining** notebooks — graph basics  
2. **Parallel** then **conditional** — fan-out and routing  
3. **Iterative** — loops and refinement  
4. **Persistence** — checkpoints, `thread_id`, state history  
5. **`chatbot_workflow.ipynb`** — tools, RAG, HITL in one place  
6. Launch **`app_chat_history_db.py`** — full product-shaped experience  

---

## Notes & gotchas

- **`langchain-community` deprecation**: `PyPDFLoader` / FAISS imports may show a sunset warning. Fine for learning; migrate later if needed.
- **DB path**: the full backend uses an absolute path next to `agentic_chatbot_db_backend.py` so Streamlit’s working directory doesn’t create orphaned `chatbot.db` files.
- **Empty threads**: new chats are not added to the sidebar until the first user message (ChatGPT-like).
- **Gemini content shape**: responses may be a string or a list of `{type, text}` parts — the UI uses `extract_text()` to normalize.
- Local artifacts (`*.db*`, `faiss_db/`, `uploads/`, `.env`) are gitignored.

---

## Requirements (summary)

See `requirements.txt` for pinned versions. Main stacks:

- `langgraph`, `langgraph-checkpoint-sqlite`
- `langchain-google-genai`, `langchain-tavily`, `langchain-community`
- `faiss-cpu`, `langchain-text-splitters`, `pypdf`
- `streamlit`, `python-dotenv`, `pydantic`

---

## License

See [LICENSE](./LICENSE).

---

## Acknowledgments

- [LangGraph](https://github.com/langchain-ai/langgraph) & LangChain teams  
- Google Gemini, Tavily, Alpha Vantage for model and tool APIs  

Happy building — unfold LangGraph one node at a time.
