"""Streamlit chat UI for the GBI Green Globes RAG assistant.

Run with: uv run streamlit run app/streamlit_app.py

Free chat works with nothing picked. The sidebar's criterion picker (area -> credit group ->
question) is built from the criteria chunks in the v1 index; picking a question shows its text
and points and boosts retrieval toward it (ADR 0004).
"""

import streamlit as st

from gbi_rag import config
from gbi_rag.generate import LLMNotReadyError, ask, label
from gbi_rag.index import get_embedder
from gbi_rag.retrieve import IndexNotReadyError, criteria_questions, get_collection

st.set_page_config(page_title="GBI Green Globes assistant", page_icon="🌿")

ANY = "(any)"
BUILD_HINT = "```bash\nuv run python -m gbi_rag.index\n```\n\nThen reload this page."


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return get_embedder()


@st.cache_resource(show_spinner="Opening index...")
def load_collection():
    return get_collection(config.PIPELINE)


@st.cache_data(show_spinner=False)
def load_questions() -> list[dict]:
    return criteria_questions(config.PIPELINE) if config.PIPELINE == "v1" else []


def check_ready() -> str | None:
    """Return a friendly error message (markdown) if something isn't set up, else None."""
    try:
        collection = load_collection()
    except IndexNotReadyError:
        return (
            f"**The document index (`{config.collection_name(config.PIPELINE)}`) hasn't been built yet.**\n\n"
            "Run discovery so the sorted docs are in `data/sorted/` and `data/catalog.csv` exists "
            "(see docs/setup.md), then:\n\n" + BUILD_HINT
        )
    if collection.count() == 0:
        load_collection.clear()
        return "**The document index is empty.**\n\nCheck that `data/catalog.csv` lists the sorted docs, then:\n\n" \
            + BUILD_HINT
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


def criterion_picker(questions: list[dict]) -> dict | None:
    """Sidebar picker: area -> credit group -> question. Returns the picked question or None."""
    st.sidebar.header("Criterion")
    if not questions:
        st.sidebar.caption("The picker needs the v1 index (PIPELINE=v1).")
        return None
    st.sidebar.caption("Optional. Pick a question to focus the answers on it, or leave it at (any).")
    areas = list(dict.fromkeys(q["area"] for q in questions))
    area = st.sidebar.selectbox("Assessment area", [ANY, *areas])
    if area == ANY:
        return None
    in_area = [q for q in questions if q["area"] == area]
    groups = {q["group"]: q["group_title"] for q in in_area}
    group = st.sidebar.selectbox("Credit group", [ANY, *groups], format_func=lambda g: g if g == ANY
                                 else f"{g} {groups[g]}")
    if group == ANY:
        return None
    in_group = {q["question"]: q for q in in_area if q["group"] == group}
    picked = st.sidebar.selectbox("Question", [ANY, *in_group], format_func=lambda n: n if n == ANY
                                  else f"{n} {in_group[n]['text'][:60]}")
    return None if picked == ANY else in_group[picked]


def show_focus(q: dict) -> None:
    points = f" · up to **{q['points']} points**" if q["points"] else ""
    st.info(f"**Focused on {q['question']}** ({q['area']} · {q['group']} {q['group_title']}){points}\n\n"
            f"{q['text']}\n\nAnswers are boosted toward this question. Pick (any) to go back to free chat.")


def show_answer(msg: dict) -> None:
    st.markdown(msg["content"])
    for caveat in msg.get("caveats", []):
        st.warning(caveat, icon="⚠️")
    if msg.get("sources"):
        with st.expander("Sources"):
            for c in msg["sources"]:
                st.markdown(f"**{label(c)}** · {c.get('document_date') or 'no date'} · score {c['score']:.3f}"
                            + (" (boosted)" if c.get("boost") else ""))
                st.text(c["text"])


st.title("GBI Green Globes assistant")
st.caption(
    "Answers come only from the GBI documents, with citations. "
    f"Model: `{config.LLM_MODEL}` via Ollama, running locally · pipeline `{config.PIPELINE}`."
)

problem = check_ready()
if problem:
    st.error(problem)
    st.stop()

load_embedder()
focus = criterion_picker(load_questions())
if focus:
    show_focus(focus)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            show_answer(msg)
        else:
            st.markdown(msg["content"])

placeholder = f"Ask about {focus['question']}..." if focus else "Ask about the Green Globes questionnaire..."
if question := st.chat_input(placeholder):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents and writing an answer..."):
                result = ask(question, pipeline=config.PIPELINE, focus=focus["question"] if focus else None)
        except (IndexNotReadyError, LLMNotReadyError) as e:
            load_collection.clear()
            st.error(str(e))
            st.stop()
        msg = {"role": "assistant", "content": result["answer"], "caveats": result["caveats"],
               "sources": result["sources"]}
        show_answer(msg)
    st.session_state.messages.append(msg)
