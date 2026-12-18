# benefit of using database for persistence is that if i refresh or close my app my chat history will 
# still be there which was not the case with agentic_chat_history_ram.py.

from importlib import metadata
import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.agentic_chatbot_db_backend import chatbot, extract_text, get_all_threads
from langchain_core.messages import HumanMessage, AIMessage
import streamlit as st
import uuid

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

def stream_assistant_tokens(user_text: str, config: dict):
    for message_chunk, metadata in chatbot.stream(
        # Checkpointer already stores prior turns for this thread_id
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="messages",
    ):
        if not isinstance(message_chunk, AIMessage):
            continue
        text = extract_text(message_chunk.content)
        if text:
            yield text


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

    # Create one sidebar button for each conversation thread
    if st.sidebar.button(
        str(thread_id),
        key=thread_id
    ):
        # Set the current thread ID to the selected thread
        st.session_state["thread_id"] = thread_id

        # Load the message history for the selected thread
        messages = load_conversation(thread_id)

        # Temporary list for converting LangGraph messages to Streamlit messages
        temp_messages = []
        for message in messages:

            # Check whether the message is sent by the user
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue

            # Convert LangGraph message to dictionary
            temp_messages.append({
                "role": role,
                "content": extract_text(message.content),
            })

        # Update the message history in session state
        st.session_state["message_history"] = temp_messages

        # rerun the streamlit app to update the interface
        st.rerun()

# ========================= Main chat interface =========================
# Display all the messages from currently selected conversation thread
for message in st.session_state["message_history"]:
    
    # Create either a user chat bubble or an assistant chat bubble
    with st.chat_message(message["role"]):
        
        # Display the message content
        st.markdown(message["content"])


# Create the chat box input
user_input = st.chat_input("Ask Anything..")

# handle user input
if user_input:

    # save the users message in streamlit session state
    st.session_state["message_history"].append({
        "role": "user", 
        "content": user_input
    })

    # Display the user message in the chat in
    with st.chat_message("user"):
        st.text(user_input)

    # Pass the current thread ID to langgraph
    # Langgraph use it to save and retrive conversation memory

    # CONFIG = {
    #     "configurable": {
    #         "thread_id": st.session_state["thread_id"]
    #     }
    # }

    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "tracing": {
            "enabled": True
        },
        "run_name": "chat_with_assistant"
    }

    # Create the assistant chat message container
    # and stream the assistant tokens one by one
    with st.chat_message("assistant"):
        ai_message = st.write_stream(stream_assistant_tokens(user_input, CONFIG))

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message or ""}
    )
