import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
from langgraph_backend.langgraph_tool_backend import chatbot, retrieve_all_threads, get_daily_quote
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
from langgraph_backend.quote import fetch_daily_quote_core


# **************************** utility functions ******************************

def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    st.session_state['message_history'] = []

    chat_num = len(st.session_state['chat_threads']) + 1
    add_thread(thread_id, f'Chat {chat_num}')

def add_thread(thread_id, title='New Chat'):
    if not any(t['id'] == thread_id for t in st.session_state['chat_threads']):
        st.session_state['chat_threads'].append({
            'id': thread_id,
            'title': title
        })

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])


    

# *************************** session setup *******************************************************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = None  

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = []

# 👉 Populate threads from DB but assign Chat numbering (not just raw IDs)
if not st.session_state['chat_threads']:
    existing_threads = retrieve_all_threads()
    for i, tid in enumerate(existing_threads, start=1):
        add_thread(tid, f"Chat {i}")

# 👉 Ensure at least one chat exists
if st.session_state['thread_id'] is None:
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    if not st.session_state['chat_threads']:
        add_thread(thread_id, "Chat 1")

# *************************** sidebar UI****************************************************************

st.sidebar.header("💡 Daily Motivation")

@st.cache_data
def fetch_quote():
    return fetch_daily_quote_core()

st.sidebar.info(fetch_quote())

if 'quote_shown' not in st.session_state:
    st.session_state['quote_shown'] = True
    st.info(fetch_quote())
st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat', key="new_chat_btn"):
    reset_chat()

st.sidebar.header('My Conversations')

for thread in st.session_state['chat_threads']:
    if st.sidebar.button(thread["title"], key=f"{thread['id']}_{thread['title']}"):
        st.session_state['thread_id'] = thread["id"]
        messages = load_conversation(thread["id"])

        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                temp_messages.append({'role': 'user', 'content': msg.content})
            elif isinstance(msg, AIMessage):
                temp_messages.append({'role': 'assistant', 'content': msg.content})
            elif isinstance(msg, ToolMessage):
                temp_messages.append({'role': 'tool', 'content': msg.content})
        
        st.session_state['message_history'] = temp_messages

# *************************** main UI ************************************************************************

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input('Type here')

if user_input:
    # Show user's message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Lazily create & update the SAME status container when any tool runs
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Stream ONLY assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    # Save assistant message
    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )