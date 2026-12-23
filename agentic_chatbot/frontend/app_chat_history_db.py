# benefit of using database for persistence is that if i refresh or close my app my chat history will 
# still be there which was not the case with agentic_chat_history_ram.py.

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.agentic_chatbot_db_backend import (
    chatbot,
    extract_text,
    get_conversation_list,
)
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import streamlit as st
import uuid
import json

# Generate a unique thread ID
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
        if kind == "tool_call":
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

# Always load sidebar from DB (newest first). Empty drafts are not listed.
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

user_input = st.chat_input("Ask anything…")

if user_input:
    # First message promotes this draft into a real sidebar conversation
    st.session_state["is_new_chat"] = False

    st.session_state["message_history"].append(
        {"role": "user", "kind": "text", "content": user_input}
    )

    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_with_assistant",
    }

    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown("Agent is thinking...")

        answer_box = st.empty()
        tool_area = st.container()

        final_answer = ""
        seen_tool_calls = set()

        for event in stream_assistant_response(user_input, CONFIG):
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

    # Rerun so the new/updated chat jumps to top of sidebar with a title
    st.rerun()
