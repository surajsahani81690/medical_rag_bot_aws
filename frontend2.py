
import streamlit as st
import requests
import uuid
import os

from dotenv import load_dotenv
from backend.guards import sanitizer, pii_detector

load_dotenv()

# ----------------------------------
# Configuration
# ----------------------------------

API_URL = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

st.set_page_config(
    page_title="Medibot",
    page_icon="🤖",
    layout="wide"
)


# ----------------------------------
# Session state initialization
# ----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = []

if "thread_titles" not in st.session_state:
    st.session_state.thread_titles = {}


# ----------------------------------
# API helper functions
# ----------------------------------

def get_threads():

    response = requests.get(
        f"{API_URL}/threads/",
        timeout=15
    )

    response.raise_for_status()

    return response.json()


def get_conversation(thread_id):

    response = requests.get(
        f"{API_URL}/threads/{thread_id}",
        timeout=30
    )

    response.raise_for_status()

    return response.json()["messages"]


def save_conversation_title(thread_id, title):

    response = requests.post(
        f"{API_URL}/threads/{thread_id}/title",
        json={"title": title},
        timeout=15
    )

    response.raise_for_status()


def response_chunks(response):

    response.encoding = "utf-8"

    for chunk in response.iter_content(
        chunk_size=1024,
        decode_unicode=True
    ):

        if chunk:
            yield chunk


# ----------------------------------
# Thread helpers
# ----------------------------------

def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():

    st.session_state.thread_id = generate_thread_id()
    st.session_state.messages = []

    st.rerun()


def load_chat(thread_id):

    try:

        messages = get_conversation(thread_id)

        st.session_state.thread_id = thread_id

        st.session_state.messages = [
            {
                "role": message["role"],
                "content": message["content"]
            }
            for message in messages
        ]

    except requests.exceptions.RequestException as e:

        st.error(f"Could not load conversation: {e}")


def set_thread_title(thread_id, text):

    if thread_id not in st.session_state.thread_titles:

        title = text.strip().replace("\n", " ")

        if len(title) > 30:
            title = title[:30] + "..."

        try:

            save_conversation_title(thread_id, title)

            st.session_state.thread_titles[thread_id] = title

        except requests.exceptions.RequestException as e:

            st.warning(f"Could not save title: {e}")


# ----------------------------------
# Sidebar
# ----------------------------------

st.title("🤖 Medibot")

st.sidebar.title("Chat History")

if st.sidebar.button("➕ New Chat"):
    reset_chat()


try:

    threads = get_threads()

    for thread in threads:

        st.session_state.thread_titles[
            thread["thread_id"]
        ] = thread["title"]

    for thread in reversed(threads):

        thread_id = thread["thread_id"]
        title = thread["title"]

        if st.sidebar.button(
            title,
            key=thread_id
        ):

            if thread_id != st.session_state.thread_id:

                load_chat(thread_id)
                st.rerun()

except requests.exceptions.RequestException:

    st.sidebar.warning("Backend unavailable")


# ----------------------------------
# Display chat history
# ----------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ----------------------------------
# Clear chat
# ----------------------------------

if st.button("🗑️ Clear Chat"):
    reset_chat()


# ----------------------------------
# User input
# ----------------------------------

user_input = st.chat_input("Ask your question")

if user_input:

    # ----------------------------------
    # Input validation
    # ----------------------------------

    if not sanitizer.check(user_input):

        st.warning("Suspicious input detected.")
        st.stop()

    # ----------------------------------
    # PII detection and masking
    # ----------------------------------

    pii_detected = pii_detector.detect(user_input)

    if pii_detected:

        st.warning(
            "Sensitive information detected and masked: "
            + ", ".join(pii_detected.keys())
        )

        user_input = pii_detector.mask(user_input)

    # ----------------------------------
    # Display sanitized user message
    # ----------------------------------

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Generate title using masked input
    set_thread_title(
        st.session_state.thread_id,
        user_input
    )

    # ----------------------------------
    # Generate assistant response
    # ----------------------------------

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Thinking..."):

                response = requests.post(
                    f"{API_URL}/chat/stream",
                    json={
                        "question": user_input,
                        "thread_id": st.session_state.thread_id
                    },
                    stream=True,
                    timeout=(15, 180)
                )

                try:

                    response.raise_for_status()

                    answer = st.write_stream(
                        response_chunks(response)
                    )

                finally:

                    response.close()

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except requests.exceptions.HTTPError as e:

            try:
                detail = e.response.json().get(
                    "detail",
                    str(e)
                )
            except Exception:
                detail = str(e)

            st.error(f"Request failed: {detail}")

        except requests.exceptions.RequestException as e:

            st.error(f"Backend connection failed: {e}")

        except Exception as e:

            st.error(f"Unexpected error: {e}")
