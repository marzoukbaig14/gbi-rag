"""Streamlit chat UI for the GBI Green Globes RAG assistant.

Run with: uv run streamlit run app/streamlit_app.py
"""

import streamlit as st

from gbi_rag import config
from gbi_rag.generate import LLMNotReadyError, generate, label
from gbi_rag.index import get_embedder
from gbi_rag.retrieve import IndexNotReadyError, get_collection, retrieve

st.set_page_config(page_title="GBI Green Globes assistant", page_icon="🌿")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return get_embedder()


@st.cache_resource(show_spinner="Opening index...")
def load_collection():
    return get_collection()


def check_ready() -> str | None:
    """Return a friendly error message (markdown) if something isn't set up, else None."""
    try:
        collection = load_collection()
    except IndexNotReadyError:
        return (
            "**The document index hasn't been built yet.**\n\n"
            "Put the GBI PDFs in `data/raw/`, then run:\n\n"
            "```bash\nuv run python -m gbi_rag.index\n```\n\nThen reload this page."
        )
    if collection.count() == 0:
        load_collection.clear()
        return (
            "**The document index is empty.**\n\n"
            "Check that `data/raw/` contains PDFs, then run:\n\n"
            "```bash\nuv run python -m gbi_rag.index\n```\n\nThen reload this page."
        )
    import ollama

    try:
        installed = {m.model for m in ollama.list().models}
    except ConnectionError:
        return (
            "**Ollama isn't running.**\n\n"
            "Start the Ollama app (or run `ollama serve` in a terminal), then reload this page."
        )
    if config.LLM_MODEL not in installed:
        return (
            f"**The model `{config.LLM_MODEL}` isn't installed in Ollama.**\n\n"
            f"```bash\nollama pull {config.LLM_MODEL}\n```\n\nThen reload this page."
        )
    return None


def show_sources(sources: list[dict]) -> None:
    with st.expander("Sources"):
        for c in sources:
            st.markdown(f"**{label(c)}** · score {c['score']:.3f}")
            st.text(c["text"])


st.title("GBI Green Globes assistant")
st.caption(
    f"Answers come only from the GBI documents, with page citations. "
    f"Model: `{config.LLM_MODEL}` via Ollama, running locally."
)

problem = check_ready()
if problem:
    st.error(problem)
    st.stop()

load_embedder()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

if question := st.chat_input("Ask about the Green Globes questionnaire..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents and writing an answer..."):
                chunks = retrieve(question)
                answer = generate(question, chunks)
        except (IndexNotReadyError, LLMNotReadyError) as e:
            load_collection.clear()
            st.error(str(e))
            st.stop()
        st.markdown(answer)
        show_sources(chunks)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": chunks})
