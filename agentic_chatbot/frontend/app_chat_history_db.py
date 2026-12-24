# benefit of using database for persistence is that if i refresh or close my app my chat history will 
# still be there which was not the case with agentic_chat_history_ram.py.

import sys
import os
import tempfile
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.agentic_chatbot_db_backend import (
    chatbot,
    extract_text,
    get_conversation_list,
    ingest_rag_document,
)
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import streamlit as st
import uuid
import json


UPLOAD_DIR = os.path.join(PROJECT_ROOT, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def generate_thread_id():
    return str(uuid.uuid4())


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


def start_new_chat():
    """Like ChatGPT: blank canvas, not listed in sidebar until first message."""
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    st.session_state["is_new_chat"] = True
    st.session_state["attached_pdf"] = None


def format_tool_args(args) -> str:
    try:
        return json.dumps(args, ensure_ascii=False)
    except TypeError:
        return str(args)


def tool_call_pill(tool_name: str) -> str:
    return f"""
    <div style="
        display:inline-flex;
        align-items:center;
        gap:8px;
        padding:8px 14px;
        margin:6px 0 12px 0;
        border-radius:999px;
        border:1px solid rgba(120,120,120,0.45);
        background:rgba(40,40,40,0.85);
        color:#e8e8e8;
        font-size:0.95rem;
        width:fit-content;
    ">
        <span style="opacity:0.8;">⚙️</span>
        <span style="color:#6ea8fe; font-weight:600;">{tool_name}</span>
    </div>
    """


def pdf_chip(filename: str) -> str:
    """ChatGPT-style PDF attachment chip."""
    return f"""
    <div style="
        display:inline-flex;
        align-items:center;
        gap:10px;
        padding:10px 14px;
        margin:4px 0 10px 0;
        border-radius:12px;
        border:1px solid rgba(220,80,80,0.35);
        background:rgba(180,40,40,0.12);
        width:fit-content;
        max-width:100%;
    ">
        <div style="
            background:#e53935;
            color:white;
            font-weight:700;
            font-size:0.72rem;
            padding:6px 8px;
            border-radius:6px;
            letter-spacing:0.04em;
        ">PDF</div>
        <div style="color:#f0f0f0; font-size:0.92rem;">{filename}</div>
    </div>
    """


def messages_to_ui_history(messages):
    temp_messages = []
    for message in messages:
        if isinstance(message, HumanMessage):
            temp_messages.append(
                {
                    "role": "user",
                    "kind": "text",
                    "content": extract_text(message.content),
                }
            )
        elif isinstance(message, AIMessage):
            text = extract_text(message.content)
            if text:
                temp_messages.append(
                    {"role": "assistant", "kind": "text", "content": text}
                )
            if getattr(message, "tool_calls", None):
                for tool_call in message.tool_calls:
                    name = tool_call.get("name")
                    if not name:
                        continue
                    temp_messages.append(
                        {
                            "role": "assistant",
                            "kind": "tool_call",
                            "tool_name": name,
                            "content": format_tool_args(tool_call.get("args", {})),
                        }
                    )
        elif isinstance(message, ToolMessage):
            temp_messages.append(
                {
                    "role": "assistant",
                    "kind": "tool_result",
                    "tool_name": message.name,
                    "content": extract_text(message.content)[:1200],
                }
            )
    return temp_messages


def render_history_item(message: dict):
    kind = message.get("kind", "text")
    with st.chat_message(message["role"]):
        if kind == "pdf":
            st.markdown(pdf_chip(message["content"]), unsafe_allow_html=True)
        elif kind == "tool_call":
            st.markdown(
                tool_call_pill(message.get("tool_name", "tool")),
                unsafe_allow_html=True,
            )
            if message.get("content"):
                with st.expander("Arguments", expanded=False):
                    st.code(message["content"], language="json")
        elif kind == "tool_result":
            with st.expander(
                f"Result from `{message.get('tool_name', 'tool')}`",
                expanded=False,
            ):
                st.code(message["content"])
        else:
            st.markdown(message["content"])


def save_uploaded_pdf(uploaded_file) -> str:
    """Persist uploaded PDF under uploads/ and return absolute path."""
    safe_name = Path(uploaded_file.name).name
    if not safe_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    dest = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{safe_name}")
    with open(dest, "wb") as f:
        f.write(uploaded_file.getvalue())
    return dest


def stream_assistant_response(user_text: str, config: dict):
    for message_chunk, metadata in chatbot.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="messages",
    ):
        node = metadata.get("langgraph_node")

        if isinstance(message_chunk, AIMessage):
            tool_calls = getattr(message_chunk, "tool_calls", None) or []
            for tool_call in tool_calls:
                name = tool_call.get("name")
                if name:
                    yield {
                        "type": "tool_call",
                        "tool_name": name,
                        "content": format_tool_args(tool_call.get("args", {})),
                    }

            text = extract_text(message_chunk.content)
            if text and node == "chat_node":
                yield {"type": "token", "content": text}

        elif isinstance(message_chunk, ToolMessage):
            yield {
                "type": "tool_result",
                "tool_name": message_chunk.name,
                "content": extract_text(message_chunk.content)[:1200],
            }


def run_assistant_turn(user_text: str):
    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_with_assistant",
    }

    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown("⏳ **Agent is thinking...**")

        answer_box = st.empty()
        tool_area = st.container()

        final_answer = ""
        seen_tool_calls = set()

        for event in stream_assistant_response(user_text, CONFIG):
            if event["type"] == "tool_call":
                thinking.markdown("⏳ **Agent is thinking...**")
                key = f"{event['tool_name']}:{event['content']}"
                if key in seen_tool_calls:
                    continue
                seen_tool_calls.add(key)

                with tool_area:
                    st.markdown(
                        tool_call_pill(event["tool_name"]),
                        unsafe_allow_html=True,
                    )
                    if event.get("content") and event["content"] not in ("{}", "null"):
                        with st.expander("Arguments", expanded=False):
                            st.code(event["content"], language="json")

                st.session_state["message_history"].append(
                    {
                        "role": "assistant",
                        "kind": "tool_call",
                        "tool_name": event["tool_name"],
                        "content": event["content"],
                    }
                )

            elif event["type"] == "tool_result":
                thinking.markdown("⏳ **Agent is thinking...**")
                with tool_area:
                    with st.expander(
                        f"Result from `{event['tool_name']}`",
                        expanded=False,
                    ):
                        st.code(event["content"])

                st.session_state["message_history"].append(
                    {
                        "role": "assistant",
                        "kind": "tool_result",
                        "tool_name": event["tool_name"],
                        "content": event["content"],
                    }
                )

            elif event["type"] == "token":
                thinking.empty()
                final_answer += event["content"]
                answer_box.markdown(final_answer)

        thinking.empty()
        if final_answer:
            answer_box.markdown(final_answer)
            st.session_state["message_history"].append(
                {"role": "assistant", "kind": "text", "content": final_answer}
            )


# ========================= App bootstrap =========================
st.set_page_config(page_title="Agentic Chatbot", page_icon="💬", layout="centered")
st.title("Agentic Chatbot with langgraph")

# initialize message history in session state
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    start_new_chat()

if "is_new_chat" not in st.session_state:
    st.session_state["is_new_chat"] = not bool(st.session_state["message_history"])

if "attached_pdf" not in st.session_state:
    st.session_state["attached_pdf"] = None

conversations = get_conversation_list()

# ========================= Sidebar =========================
st.sidebar.title("Chats")

if st.sidebar.button("＋ New chat", use_container_width=True):
    start_new_chat()
    st.rerun()

st.sidebar.caption("Recent")

if not conversations:
    st.sidebar.write("No conversations yet")
else:
    for convo in conversations:
        thread_id = convo["thread_id"]
        title = convo["title"]
        is_active = (
            thread_id == st.session_state["thread_id"]
            and not st.session_state.get("is_new_chat", False)
        )
        label = f"• {title}" if is_active else title

        if st.sidebar.button(
            label,
            key=f"convo-{thread_id}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["thread_id"] = thread_id
            st.session_state["is_new_chat"] = False
            st.session_state["message_history"] = messages_to_ui_history(
                load_conversation(thread_id)
            )
            st.rerun()

# ========================= Main chat =========================
if not st.session_state["message_history"]:
    st.markdown("### How can I help you today?")

for message in st.session_state["message_history"]:
    render_history_item(message)

# Show currently attached PDF (ChatGPT-style chip above the composer)
if st.session_state.get("attached_pdf"):
    st.markdown(
        pdf_chip(st.session_state["attached_pdf"]["name"]),
        unsafe_allow_html=True,
    )
    st.caption("PDF attached — ask questions about this document.")

# ChatGPT-like composer: text + PDF attachment via the + / paperclip control
chat_value = st.chat_input(
    "Ask anything…",
    accept_file=True,
    file_type=["pdf"],
)

if chat_value:
    # Streamlit may return str (older) or ChatInputValue (with .text / .files)
    if isinstance(chat_value, str):
        user_text = chat_value.strip()
        uploaded_files = []
    else:
        user_text = (chat_value.text or "").strip()
        uploaded_files = list(chat_value.files or [])

    pdf_files = [f for f in uploaded_files if f.name.lower().endswith(".pdf")]

    # --- PDF upload / ingest (no text required) ---
    if pdf_files:
        uploaded = pdf_files[0]
        with st.chat_message("user"):
            st.markdown(pdf_chip(uploaded.name), unsafe_allow_html=True)

        st.session_state["message_history"].append(
            {"role": "user", "kind": "pdf", "content": uploaded.name}
        )
        st.session_state["is_new_chat"] = False

        with st.chat_message("assistant"):
            with st.spinner("Reading PDF and building search index…"):
                try:
                    saved_path = save_uploaded_pdf(uploaded)
                    result = ingest_rag_document(saved_path)
                except Exception as exc:
                    result = {"status": "error", "message": str(exc)}

            if result.get("status") == "ok":
                st.session_state["attached_pdf"] = {
                    "name": uploaded.name,
                    "path": saved_path,
                    "chunks": result.get("chunks"),
                    "pages": result.get("pages"),
                }
                ack = (
                    f"I've indexed **{uploaded.name}** "
                    f"({result.get('pages', '?')} pages, "
                    f"{result.get('chunks', '?')} chunks). "
                    "Ask me anything about this PDF."
                )
                st.markdown(ack)
                st.session_state["message_history"].append(
                    {"role": "assistant", "kind": "text", "content": ack}
                )
            else:
                err = result.get("message", "Failed to process PDF.")
                st.error(err)
                st.session_state["message_history"].append(
                    {"role": "assistant", "kind": "text", "content": err}
                )

        # If user also typed a question with the PDF, answer it next
        if user_text:
            st.session_state["message_history"].append(
                {"role": "user", "kind": "text", "content": user_text}
            )
            with st.chat_message("user"):
                st.text(user_text)
            run_assistant_turn(user_text)

        st.rerun()

    # --- Text-only message ---
    elif user_text:
        st.session_state["is_new_chat"] = False
        st.session_state["message_history"].append(
            {"role": "user", "kind": "text", "content": user_text}
        )
        with st.chat_message("user"):
            st.text(user_text)
        run_assistant_turn(user_text)
        st.rerun()
