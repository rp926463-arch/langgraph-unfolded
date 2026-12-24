from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
import sqlite3

# tools
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import requests

#RAG
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

#HITL
from langgraph.types import interrupt, Command

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)

# Embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Persist FAISS next to this backend file (stable regardless of process CWD)
FAISS_DIR = os.path.join(os.path.dirname(__file__), "faiss_db")
_retriever = None


def _faiss_index_exists() -> bool:
    return os.path.exists(os.path.join(FAISS_DIR, "index.faiss"))


def _make_retriever(vector_store):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )


def ingest_rag_document(file_path: str) -> dict:
    """Load a PDF, chunk it, and add it to the FAISS index."""
    global _retriever

    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    if not chunks:
        return {
            "status": "error",
            "message": "No text could be extracted from this PDF.",
            "file": os.path.basename(file_path),
        }

    if _faiss_index_exists():
        vector_store = FAISS.load_local(
            folder_path=FAISS_DIR,
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )
        vector_store.add_documents(chunks)
    else:
        os.makedirs(FAISS_DIR, exist_ok=True)
        vector_store = FAISS.from_documents(chunks, embeddings)

    vector_store.save_local(FAISS_DIR)
    _retriever = _make_retriever(vector_store)

    return {
        "status": "ok",
        "file": os.path.basename(file_path),
        "pages": len(docs),
        "chunks": len(chunks),
    }


def get_retriever():
    """Return a FAISS retriever, loading from disk if needed."""
    global _retriever

    if _retriever is not None:
        return _retriever

    if not _faiss_index_exists():
        raise FileNotFoundError(
            "No PDF has been indexed yet. Upload a PDF first."
        )

    vector_store = FAISS.load_local(
        folder_path=FAISS_DIR,
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )
    _retriever = _make_retriever(vector_store)
    return _retriever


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

@tool
def rag_tool(query: str) -> str:
    """
    Retrieve relevant information from the PDF document.

    Use this tool when the user asks factual or conceptual questions
    that may be answered using the stored PDF documents.

    Args:
        query: The question or search query used to retrieve PDF content.
    """
    try:
        documents = get_retriever().invoke(query)
    except FileNotFoundError as exc:
        return str(exc)

    if not documents:
        return "No relevant information was found in the PDF."

    formatted_documents = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page", "Unknown page")

        formatted_documents.append(
            f"Document {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(formatted_documents)

@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes" / anything else).
    """
    # This pauses the graph and returns control to the caller
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }
    
    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {symbol} was declined by human.",
            "symbol": symbol,
            "quantity": quantity,
        }

# Make tool list
tools = [search_tool, get_stock_price, rag_tool, purchase_stock]

#Make the LLM tool aware
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# def chat_node(state: ChatState) -> ChatState:
#     message = state["messages"]
#     llm_response = llm_with_tools.invoke(message)
#     return {"messages": [llm_response]}

def chat_node(state: ChatState):
    """LLM node that can answer directly or call an appropriate tool."""

    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"

            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `tavily_search` / search tool for current events, recent information, "
            "or information that requires an internet search.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `purchase_stock` when the user wants to buy shares. "
            "This tool requires human approval before completing.\n\n"

            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
            "After receiving a tool result, provide a clear and helpful final answer."
        )
    )

    messages = [
        system_message,
        *state["messages"]
    ]
    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}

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


# # -------------------
# # Simple usage example (CLI with HITL) execute using backend/python agentic_chatbot_db_backend.py
# # -------------------
# if __name__ == "__main__":
#     print("🤖 Agentic Chatbot CLI\n")
#     print("Type 'exit' to quit.\n")
    
#     # Use a fixed thread_id so the conversation is persisted in memory
#     thread_id = "demo-thread"

#     while True:
#         user_input = input("You: ")
#         if user_input.lower().strip() in {"exit", "quit"}:
#             print("Goodbye!")
#             break

#         # Build initial state for this turn
#         state = {"messages": [HumanMessage(content=user_input)]}

#         # Run the graph (may hit an interrupt)
#         result = chatbot.invoke(
#             state,
#             config={"configurable": {"thread_id": thread_id}},
#         )

#         # Check for HITL interrupt from purchase_stock
#         interrupts = result.get("__interrupt__", [])

#         if interrupts:
#             # Our interrupt payload is the string we passed to interrupt(...)
#             prompt_to_human = interrupts[0].value
#             print(f"HITL: {prompt_to_human}")
#             decision = input("Your decision: ").strip().lower()

#             # Resume graph with the human decision ("yes" / "no" / whatever)
#             result = chatbot.invoke(
#                 Command(resume=decision),
#                 config={"configurable": {"thread_id": thread_id}},
#             )

#         # Get the latest message from the assistant
#         messages = result["messages"]
#         last_msg = messages[-1]
#         print(f"Bot: {last_msg.content[0]['text']}\n")

