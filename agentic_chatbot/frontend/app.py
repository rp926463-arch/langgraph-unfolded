from backend.agentic_chatbot_backend import chatbot, extract_text
from langchain_core.messages import HumanMessage
import streamlit as st


st.title("Agentic Chatbot with langgraph")

thread_id = "1"
CONFIG = {"configurable": {"thread_id": thread_id}}

# initialize message history in session state
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# loading message history from session state
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

def stream_assistant_tokens(user_text: str):
    for message_chunk, metadata in chatbot.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=CONFIG,
        stream_mode="messages",
    ):
        text = extract_text(message_chunk.content)
        if text:
            yield text

user_input = st.chat_input("Ask Anything..")

# handle user input
if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        ai_message = st.write_stream(stream_assistant_tokens(user_input))

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message or ""}
    )
