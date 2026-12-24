# benefit of using database for persistence is that if i refresh or close my app my chat history will 
# still be there which was not the case with agentic_chat_history_ram.py.

import sys
import os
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
from langgraph.types import Command
import streamlit as st
import uuid
import json


UPLOAD_DIR = os.path.join(PROJECT_ROOT, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def generate_thread_id():
    return str(uuid.uuid4())


def thread_config():
    return {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_with_assistant",
    }


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


def start_new_chat():
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    st.session_state["is_new_chat"] = True
    st.session_state["attached_pdf"] = None
    st.session_state["pending_hitl"] = None


def format_tool_args(args) -> str:
    try:
        return json.dumps(args, ensure_ascii=False)
    except TypeError:
        return str(args)


def tool_call_pill(tool_name: str) -> str:
    return f"""
    <div style="
        display:inline-flex; align-items:center; gap:8px;
        padding:8px 14px; margin:6px 0 12px 0; border-radius:999px;
        border:1px solid rgba(120,120,120,0.45);
        background:rgba(40,40,40,0.85); color:#e8e8e8; font-size:0.95rem;
        width:fit-content;
    ">
        <span style="opacity:0.8;">⚙️</span>
        <span style="color:#6ea8fe; font-weight:600;">{tool_name}</span>
    </div>
    """


def pdf_chip(filename: str) -> str:
    return f"""
    <div style="
        display:inline-flex; align-items:center; gap:10px;
        padding:10px 14px; margin:4px 0 10px 0; border-radius:12px;
        border:1px solid rgba(220,80,80,0.35); background:rgba(180,40,40,0.12);
        width:fit-content; max-width:100%;
    ">
        <div style="
            background:#e53935; color:white; font-weight:700; font-size:0.72rem;
            padding:6px 8px; border-radius:6px; letter-spacing:0.04em;
        ">PDF</div>
        <div style="color:#f0f0f0; font-size:0.92rem;">{filename}</div>
    </div>
    """


def hitl_card_html(prompt: str) -> str:
    """Cursor-like waiting-for-approval banner."""
    safe = (
        str(prompt)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return f"""
    <div style="
        border:1px solid rgba(245, 166, 35, 0.45);
        background: linear-gradient(180deg, rgba(245,166,35,0.12), rgba(30,30,30,0.9));
        border-radius:12px; padding:14px 16px; margin:8px 0 12px 0;
    ">
      <div style="display:flex; align-items:center; gap:8px; margin-bottom:8px;">
        <span style="font-size:1.1rem;">⏸️</span>
        <span style="color:#f5a623; font-weight:700; letter-spacing:0.02em;">
          Waiting for approval
        </span>
      </div>
      <div style="
        display:inline-flex; align-items:center; gap:8px;
        padding:6px 12px; border-radius:999px; margin-bottom:10px;
        border:1px solid rgba(120,120,120,0.45); background:rgba(20,20,20,0.7);
      ">
        <span>⚙️</span>
        <span style="color:#6ea8fe; font-weight:600;">purchase_stock</span>
      </div>
      <div style="color:#e8e8e8; font-size:0.95rem; line-height:1.45;">{safe}</div>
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
        elif kind == "hitl":
            st.markdown(hitl_card_html(message["content"]), unsafe_allow_html=True)
            decision = message.get("decision")
            if decision:
                st.caption(f"Decision: **{decision}**")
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
    safe_name = Path(uploaded_file.name).name
    if not safe_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")
    dest = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{safe_name}")
    with open(dest, "wb") as f:
        f.write(uploaded_file.getvalue())
    return dest


def get_pending_interrupt(config: dict):
    """Return interrupt payload string if the graph is paused for HITL."""
    snapshot = chatbot.get_state(config)
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def append_stream_event(event: dict, tool_area, thinking, answer_box, seen_tool_calls):
    """Apply one streamed event to UI + message_history. Returns updated final_answer delta."""
    final_delta = ""

    if event["type"] == "tool_call":
        thinking.markdown("⏳ **Agent is thinking...**")
        key = f"{event['tool_name']}:{event['content']}"
        if key not in seen_tool_calls:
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
            with st.expander(f"Result from `{event['tool_name']}`", expanded=False):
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
        final_delta = event["content"]

    return final_delta


def iter_graph_stream(input_payload, config: dict):
    for message_chunk, metadata in chatbot.stream(
        input_payload,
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


def run_graph_turn(input_payload, config: dict):
    """
    Stream a graph turn. If purchase_stock interrupts, store pending HITL
    and return without finishing the assistant reply.
    """
    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown("⏳ **Agent is thinking...**")
        answer_box = st.empty()
        tool_area = st.container()
        hitl_box = st.empty()

        final_answer = ""
        seen_tool_calls = set()

        for event in iter_graph_stream(input_payload, config):
            delta = append_stream_event(
                event, tool_area, thinking, answer_box, seen_tool_calls
            )
            if delta:
                final_answer += delta
                answer_box.markdown(final_answer)

        interrupt_prompt = get_pending_interrupt(config)
        if interrupt_prompt:
            thinking.empty()
            hitl_box.markdown(hitl_card_html(interrupt_prompt), unsafe_allow_html=True)
            st.session_state["pending_hitl"] = {
                "prompt": str(interrupt_prompt),
                "thread_id": st.session_state["thread_id"],
            }
            st.session_state["message_history"].append(
                {
                    "role": "assistant",
                    "kind": "hitl",
                    "content": str(interrupt_prompt),
                    "decision": None,
                }
            )
            return

        thinking.empty()
        if final_answer:
            answer_box.markdown(final_answer)
            st.session_state["message_history"].append(
                {"role": "assistant", "kind": "text", "content": final_answer}
            )


def resume_hitl(decision: str):
    """Resume a paused purchase_stock interrupt (Cursor-style approve/reject)."""
    pending = st.session_state.get("pending_hitl")
    if not pending:
        return

    # Mark decision on the last HITL history item
    for item in reversed(st.session_state["message_history"]):
        if item.get("kind") == "hitl" and not item.get("decision"):
            item["decision"] = "Approved" if decision == "yes" else "Rejected"
            break

    st.session_state["pending_hitl"] = None
    config = thread_config()
    run_graph_turn(Command(resume=decision), config)


# ========================= App bootstrap =========================
st.set_page_config(page_title="Agentic Chatbot", page_icon="💬", layout="centered")
st.title("Agentic Chatbot with langgraph")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    start_new_chat()

if "is_new_chat" not in st.session_state:
    st.session_state["is_new_chat"] = not bool(st.session_state["message_history"])

if "attached_pdf" not in st.session_state:
    st.session_state["attached_pdf"] = None

if "pending_hitl" not in st.session_state:
    st.session_state["pending_hitl"] = None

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
            disabled=bool(st.session_state.get("pending_hitl")),
        ):
            st.session_state["thread_id"] = thread_id
            st.session_state["is_new_chat"] = False
            st.session_state["pending_hitl"] = None
            st.session_state["message_history"] = messages_to_ui_history(
                load_conversation(thread_id)
            )
            # Restore HITL card if this thread is still interrupted
            prompt = get_pending_interrupt(
                {"configurable": {"thread_id": thread_id}}
            )
            if prompt:
                st.session_state["pending_hitl"] = {
                    "prompt": str(prompt),
                    "thread_id": thread_id,
                }
            st.rerun()

# ========================= Main chat =========================
if not st.session_state["message_history"]:
    st.markdown("### How can I help you today?")

pending = st.session_state.get("pending_hitl")
for message in st.session_state["message_history"]:
    # Skip undecided HITL rows while the interactive approval card is shown
    if (
        message.get("kind") == "hitl"
        and not message.get("decision")
        and pending
    ):
        continue
    render_history_item(message)

# Cursor-style approval actions (shown while graph is paused)
if pending and pending.get("thread_id") == st.session_state["thread_id"]:
    st.markdown(hitl_card_html(pending["prompt"]), unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        if st.button("Reject", use_container_width=True, type="secondary"):
            resume_hitl("no")
            st.rerun()
    with right:
        if st.button("Approve", use_container_width=True, type="primary"):
            resume_hitl("yes")
            st.rerun()
    st.caption("Human approval required before the agent can continue.")

if st.session_state.get("attached_pdf"):
    st.markdown(
        pdf_chip(st.session_state["attached_pdf"]["name"]),
        unsafe_allow_html=True,
    )
    st.caption("PDF attached — ask questions about this document.")

chat_disabled = bool(st.session_state.get("pending_hitl"))
chat_value = st.chat_input(
    "Ask anything…" if not chat_disabled else "Approve or reject the pending action…",
    accept_file=True,
    file_type=["pdf"],
    disabled=chat_disabled,
)

if chat_value and not chat_disabled:
    if isinstance(chat_value, str):
        user_text = chat_value.strip()
        uploaded_files = []
    else:
        user_text = (chat_value.text or "").strip()
        uploaded_files = list(chat_value.files or [])

    pdf_files = [f for f in uploaded_files if f.name.lower().endswith(".pdf")]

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

        if user_text:
            st.session_state["message_history"].append(
                {"role": "user", "kind": "text", "content": user_text}
            )
            with st.chat_message("user"):
                st.text(user_text)
            run_graph_turn(
                {"messages": [HumanMessage(content=user_text)]},
                thread_config(),
            )

        st.rerun()

    elif user_text:
        st.session_state["is_new_chat"] = False
        st.session_state["message_history"].append(
            {"role": "user", "kind": "text", "content": user_text}
        )
        with st.chat_message("user"):
            st.text(user_text)
        run_graph_turn(
            {"messages": [HumanMessage(content=user_text)]},
            thread_config(),
        )
        st.rerun()
