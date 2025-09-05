from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.tools import tool
from langgraph_backend.langgraph_rag_backend import rag_answer
from langgraph_backend.quote import fetch_daily_quote_core
from dotenv import load_dotenv
import sqlite3
import requests
import os
import streamlit as st

load_dotenv()

# ----------------------------
# 1. LLM
# ------------------------------------

llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0
    )

# ---------------------------------
# 2. Tools
# -------------------------------

# Tools
search_tool = DuckDuckGoSearchResults(region = "us-en")

news_tool = DuckDuckGoSearchResults(region="us-en", max_results=5)


@tool
def translate_text(text: str, target_lang: str) -> str:
    """
    Translate text to a target language using Gemini.
    Example: translate_text("Hello", "French")
    """
    prompt = f"Translate the following text to {target_lang}: {text}"
    response = llm.invoke(prompt)
    return response.content


@tool
def calculator(first_num: float, second_num : float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operation : add, sub, mul, div
    """

    try:
        if operation == 'add':
            result = first_num + second_num
        elif operation == 'sub':
            result = first_num - second_num
        elif operation == 'mul':
            result = first_num * second_num
        elif operation == 'div':
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}"}
        
        return {"first_num" : first_num, "second_num": second_num, "operation" : operation, "result" : result}
    except Exception as e:
        return {"error": str(e)}
    

@tool
def get_stock_price(symbol: str) -> str:
    """
    Fetch latest stock price for a given symbol (e.g., 'AAPL','TSLA')
    using Alpha Vantage API.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=94QBFZZQVZW9XK71"
    r = requests.get(url)
    data = r.json()

    try:
        price = data["Global Quote"]["05. price"]
        return f"The latest price of {symbol} is ${price}"
    except KeyError:
        return f"Could not fetch price for {symbol}. Make sure the symbol is correct or try again later."
    
    
@tool
def get_daily_quote(tool_input: str = "") -> str:
    """Fetch a random motivational quote for LangChain agent"""
    return fetch_daily_quote_core()

@tool
def analyze_sentiment(text: str) -> str:
    """
    Analyze the sentiment of the given text.
    Returns: Positive, Neutral, or Negative
    """
    prompt = f"Analyze the sentiment of the following text and reply with only one word: Positive, Neutral, or Negative.\n\nText: {text}"
    response = llm.invoke(prompt)
    return response.content.strip()

# Make a tool list
tools = [get_stock_price, search_tool, calculator, get_daily_quote,news_tool, translate_text, analyze_sentiment]

# Make the LLM tool-aware
llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------
# 3. State
# ---------------------------------------

# state
class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

# -------------------------------
# 4. Nodes
# ---------------------------------------

# graph nodes
def chat_node(state: ChatState):
    """Central LLM node → decides chat/tool/rag."""
    messages = state["messages"]
    last_msg = messages[-1].content.lower()

    # Get sentiment
    sentiment = analyze_sentiment(last_msg)

    # Adjust prompt based on sentiment
    if sentiment.lower() == "negative":
        adjustment_prompt = "Reply in a kind and empathetic tone."
    elif sentiment.lower() == "positive":
        adjustment_prompt = "Reply in an upbeat and friendly tone."
    else:
        adjustment_prompt = "Reply normally."

    # 1. Simple routing for RAG
    if "document" in last_msg or "knowledge" in last_msg or "explain" in last_msg:
        return {"route": "rag"}

    # 2. Check for quote/motivation keywords
    if "quote" in last_msg or "motivation" in last_msg:
        response = llm_with_tools.invoke(messages)
        return {"messages": [response], "route": "tools"}

    # 3. General LLM response
    response = llm_with_tools.invoke(messages+ [AIMessage(content=adjustment_prompt)])
    if getattr(response, "tool_calls", None):
        return {"messages": [response], "route": "tools"}
    else:
        return {"messages": [response], "route": "chat"}


tool_node = ToolNode(tools)



def rag_node(state: ChatState):
    query = state["messages"][-1].content
    answer = rag_answer(query)
    return {"messages": [AIMessage(content=f"(From RAG) {answer}")], "route": "chat"}
# ----------------------------------
# 5. Checkpointer 
# --------------------------------------

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)


# --------------------------
# 6. Graph
# ---------------------------------

# graph structure
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)
graph.add_node("rag_node", rag_node)

graph.add_edge(START, "chat_node")

# Custom conditional edges
graph.add_conditional_edges(
    "chat_node",
    lambda state: state.get("route", "chat"),
    {
        "chat": END,
        "tools": "tools",
        "rag": "rag_node"
    },
)


graph.add_edge("tools","chat_node")
graph.add_edge("rag_node", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# --------------------------
# 7. Helper
# -----------------------------

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)