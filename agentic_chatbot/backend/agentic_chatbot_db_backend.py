from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
import sqlite3

# tools
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import requests

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)

# Tools
search_tool = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)

@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock price for a ticker symbol using Alpha Vantage."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {"error": "ALPHA_VANTAGE_API_KEY is not set"}

    response = requests.get(
        "https://www.alphavantage.co/query",
        params={
            "function": "GLOBAL_QUOTE",
            "symbol": symbol,
            "apikey": api_key,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()

# Make tool list
tools = [search_tool, get_stock_price]

#Make the LLM tool aware
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState) -> ChatState:
    message = state["messages"]
    llm_response = llm_with_tools.invoke(message)
    return {"messages": [llm_response]}

tool_node = ToolNode(tools)

def extract_text(content) -> str:
    """Gemini may return content as str, a text-part dict, or a list of parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "") or ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)

# Always use a DB next to this backend file (not dependent on process CWD)
DB_PATH = os.path.join(os.path.dirname(__file__), "chatbot.db")
conn = sqlite3.connect(database=DB_PATH, check_same_thread=False)
memory = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=memory)

def get_all_threads():
    """Return thread IDs sorted by most recent checkpoint first."""
    latest_by_thread = {}

    for ckpt in memory.list(None):
        thread_id = ckpt.config.get("configurable", {}).get("thread_id")
        checkpoint_id = ckpt.config.get("configurable", {}).get("checkpoint_id", "")
        if not thread_id:
            continue
        # LangGraph checkpoint_ids are time-ordered; keep the newest per thread
        if (
            thread_id not in latest_by_thread
            or checkpoint_id > latest_by_thread[thread_id]
        ):
            latest_by_thread[thread_id] = checkpoint_id

    return sorted(
        latest_by_thread.keys(),
        key=lambda tid: latest_by_thread[tid],
        reverse=True,
    )


def _title_from_messages(messages) -> str:
    """ChatGPT-style title: first user message, truncated."""
    for message in messages:
        if isinstance(message, HumanMessage):
            text = extract_text(message.content).strip().replace("\n", " ")
            if text:
                return text[:48] + ("…" if len(text) > 48 else "")
    return "New chat"


def get_conversation_list():
    """
    Conversations for the sidebar, ChatGPT-style:
    - only threads that already have messages
    - newest activity first
    - human-readable titles from the first user message
    """
    conversations = []
    for thread_id in get_all_threads():
        state = chatbot.get_state({"configurable": {"thread_id": thread_id}})
        messages = state.values.get("messages", [])
        if not messages:
            continue
        conversations.append(
            {
                "thread_id": thread_id,
                "title": _title_from_messages(messages),
            }
        )
    return conversations

