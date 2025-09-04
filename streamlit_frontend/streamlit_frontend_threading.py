import streamlit as st
from langgraph_backend.langgraph_tool_backend import chatbot
from langchain_core.messages import HumanMessage, AIMessage
import uuid

# **************************** utility functions ******************************

def generate_thread_id():
    thread_id = uuid.uuid4()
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

# 👉 Ensure first chat always exists
if st.session_state['thread_id'] is None:
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id, "Chat 1")



# *************************** sidebar UI****************************************************************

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
            role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
            temp_messages.append({'role': role, 'content': msg.content})
        
        st.session_state['message_history'] = temp_messages



# *************************** main UI ************************************************************************


for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])


user_input = st.chat_input('Type here')


if user_input:

    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}


# first add the message to message_history
    with st.chat_message("assistant"):
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            ):
                if isinstance(message_chunk, AIMessage):
                    # yield only assistant tokens
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})