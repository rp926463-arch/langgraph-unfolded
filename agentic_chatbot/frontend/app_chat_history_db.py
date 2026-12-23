# benefit of using database for persistence is that if i refresh or close my app my chat history will 
# still be there which was not the case with agentic_chat_history_ram.py.

import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.agentic_chatbot_db_backend import chatbot, extract_text, get_all_threads
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import streamlit as st
import uuid
import json

# Generate a unique thread ID
def generate_thread_id():
    return str(uuid.uuid4())

# Add new thread id to conversation list
def add_thread(thread_id):
    # prevent same thread for getting added multiple times
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

# Load the message history for a specific thread
def load_conversation(thread_id):

    # Get the saved state for the selected thread
    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    # Return saved messages from the state
    # Return an empty list if no messages are found
    return state.values.get("messages", [])

# Create completely new chat conversation
def reset_chat():

    # Generate and assign a new thread ID
    st.session_state["thread_id"] = generate_thread_id()

    # Clear the current chat messages from the UI
    st.session_state["message_history"] = []

    # Add a new thread to the conversation list
    add_thread(st.session_state["thread_id"])


def format_tool_args(args) -> str:
    try:
        return json.dumps(args, ensure_ascii=False)
    except TypeError:
        return str(args)


def tool_call_pill(tool_name: str) -> str:
    """Render a compact tool-call chip like the agent UI screenshot."""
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
    """Convert LangGraph messages into Streamlit chat history, including tool events."""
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


st.title("Agentic Chatbot with langgraph")

# initialize message history in session state
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# create list for storing all conversation thread IDs
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()

# Create a thread id when app runs for the first time
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

# Add the current thread to the conversation list
add_thread(st.session_state["thread_id"])

# ========================= Sidebar threading feature =========================
# Add side bar for selecting conversation thread using streamlit sidebar
st.sidebar.title("My Conversation")


# Create button to add new thread
if st.sidebar.button("New Chat"):
    # reset current chat and create new thread
    reset_chat()

    # rerun the streamlit app to update the interface
    st.rerun()

# Display all the conversation threads in reverse order
# This shows newest conversations at the top of the sidebar
for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id), key=thread_id):
        st.session_state["thread_id"] = thread_id

        # Load the message history for the selected thread
        messages = load_conversation(thread_id)
        st.session_state["message_history"] = messages_to_ui_history(messages)
        st.rerun()

# ========================= Main chat interface =========================
for message in st.session_state["message_history"]:
    render_history_item(message)

user_input = st.chat_input("Ask Anything..")

# handle user input
if user_input:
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
        thinking.markdown("⏳ **Agent is thinking...**")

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
