import asyncio
import os
import re
import threading
import logging
import warnings
from pathlib import Path
from uuid import uuid4

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.CRITICAL)
logging.getLogger("huggingface_hub").setLevel(logging.CRITICAL)

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

from core.orchestrator import build_deep_agent
# Guardrails disabled for now (NeMo is heavy for free hosting).
# from core.guardrails import validate_agent_input
from rag.service import get_rag_service, resolve_image


st.set_page_config(
    page_title="Deep Agent Orchestrator",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource
def get_event_loop():
    """One long-lived loop so async clients aren't bound to a closed loop."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def run_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, get_event_loop()).result()


@st.cache_resource
def get_agent():
    return run_async(build_deep_agent())


IMAGE_MARKER = r"\[\[image:([a-f0-9]{16}_[1-9]\d*)\]\]"
NOT_COVERED = re.compile(
    r"(don't|do not|doesn't|does not) (cover|contain|mention)|no relevant|couldn't find|could not find",
    re.IGNORECASE,
)


def figures_from_turn(messages) -> list[str]:
    """Image markers returned by document search during the latest turn.

    The LLM often drops [[image:...]] markers when rewording an answer, so
    we recover them from the tool results instead of relying on it.
    """
    last_user = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=-1,
    )
    found = []
    for message in messages[last_user + 1:]:
        if isinstance(message, ToolMessage) and message.name in ("query_rag_pipeline", "task"):
            found += re.findall(IMAGE_MARKER, extract_text(message))
    return list(dict.fromkeys(found))


def render_answer(content: str):
    """Display answer text and referenced figures."""
    pattern = IMAGE_MARKER
    image_ids = list(dict.fromkeys(re.findall(pattern, content)))

    st.markdown(re.sub(pattern, "", content))

    for image_id in image_ids:
        record = resolve_image(image_id)

        if record:
            st.image(
                record["path"],
                caption=f"Figure from page {record['page']}",
            )
        else:
            st.caption(f"Saved image unavailable: {image_id}")


def render_todos(todos, expanded=False):
    if not todos:
        return

    with st.expander("📋 Task Plan Execution", expanded=expanded):
        for task in todos:
            status = task.get("status", "pending")
            label = task.get("content") or task.get("task") or "Task"
            icon = "✅" if status == "completed" else "⏳"

            st.markdown(f"{icon} **{label}** ({status})")


def extract_text(message):
    content = message.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    return ""


deep_agent = get_agent()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session_{uuid4().hex}"

if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:
    st.header("📚 Knowledge Base")
    st.markdown(
        "Upload documents (`.pdf`, `.md`, `.csv`, `.txt`) "
        "to index into your knowledge base."
    )

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "md", "csv", "txt"],
    )

    if uploaded_file is not None and st.button("Index Document"):
        try:
            uploads_dir = BASE_DIR / "uploads"
            uploads_dir.mkdir(parents=True, exist_ok=True)

            file_path = uploads_dir / Path(uploaded_file.name).name
            file_path.write_bytes(uploaded_file.getbuffer())

            with st.spinner("Extracting PDF figures and indexing text..."):
                result = get_rag_service().index_file(str(file_path))

            if result.startswith("Indexing failed"):
                st.error(result)
            else:
                st.success(result)

        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    st.markdown("---")
    st.markdown("### Session Management")
    st.text(f"Active Thread:\n{st.session_state.thread_id}")

    if st.button("🗑️ Reset Chat & Memory"):
        st.session_state.messages = []
        st.session_state.thread_id = f"session_{uuid4().hex}"
        st.rerun()

    st.markdown("---")
    st.markdown("### System Capabilities")
    st.markdown("- 🐘 **PostgreSQL Memory**")
    st.markdown("- 🔍 **RAG Specialist** — Pinecone hybrid retrieval (dense + sparse)")
    st.markdown("- 🖼️ **PDF Figures** — PyMuPDF + Gemini vision")
    st.markdown("- 🌦️ **Weather, Currency & Holiday Specialists**")
    # st.markdown("- 🛡️ **Input Guardrails**")


# Main chat
st.title("🤖 Deep Agent Master Orchestrator")
st.markdown(
    "Multi-agent assistance with document retrieval, "
    "extracted PDF figures, and PostgreSQL conversation memory."
)


# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_answer(message["content"])
            render_todos(message.get("todos", []))
        else:
            st.markdown(message["content"])


# Handle new input
if prompt := st.chat_input("What would you like assistance with?"):
    # try:
    #     clean_prompt = run_async(validate_agent_input(prompt))
    # except (ValueError, RuntimeError) as guard_error:
    #     st.error(f"🛡️ Security Alert: {guard_error}")
    #     st.stop()
    clean_prompt = prompt.strip()

    st.session_state.messages.append({
        "role": "user",
        "content": clean_prompt,
    })

    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        try:
            config = {
                "configurable": {
                    "thread_id": st.session_state.thread_id,
                }
            }

            with st.spinner("Orchestrator planning and executing tasks..."):
                response = deep_agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": clean_prompt,
                            }
                        ]
                    },
                    config=config,
                )

            messages = response.get("messages", [])
            final_content = "No final assistant response returned."

            # Extract the final assistant message, not a tool result.
            for message in reversed(messages):
                if isinstance(message, AIMessage) and not message.tool_calls:
                    text = extract_text(message).strip()

                    if text:
                        final_content = text
                        break

            extracted_todos = response.get("todos")

            if extracted_todos is None:
                extracted_todos = []

                for message in reversed(messages):
                    found = False

                    for call in getattr(message, "tool_calls", []) or []:
                        if call.get("name") == "write_todos":
                            extracted_todos = call.get("args", {}).get(
                                "todos", []
                            )
                            found = True
                            break

                    if found:
                        break

            # Attach figures the search returned if the LLM dropped the markers.
            if not re.search(IMAGE_MARKER, final_content) and not NOT_COVERED.search(final_content):
                markers = figures_from_turn(messages)
                if markers:
                    final_content += "\n\n" + " ".join(f"[[image:{m}]]" for m in markers)

            render_answer(final_content)
            render_todos(extracted_todos, expanded=True)

            # Preserve markers so figures reappear in chat history.
            st.session_state.messages.append({
                "role": "assistant",
                "content": final_content,
                "todos": extracted_todos,
            })

        except Exception as exc:
            st.error(f"Agent Execution Error: {exc}")