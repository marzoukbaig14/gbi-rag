"""Streamlit chat UI for the GBI Green Globes RAG assistant.

Run with: uv run streamlit run app/streamlit_app.py

Free chat is the default. The sidebar's "Focus on a question (optional)" picker (area -> credit
group -> question) is built from the criteria chunks in the v1 index; picking a question shows its
text, points and linked Wake Tech examples, and boosts retrieval toward it (ADR 0004, 0005).
"""

import streamlit as st

from gbi_rag import config
from gbi_rag.generate import LLMNotReadyError, ask, warm_up
from gbi_rag.index import get_embedder
from gbi_rag.present import display_label, doc_markdown, doc_path, is_manual, project_examples, snippet
from gbi_rag.retrieve import IndexNotReadyError, criteria_questions, get_collection

st.set_page_config(page_title="GBI Green Globes assistant", page_icon="🌿", layout="wide")

ANY = "(any)"
BUILD_HINT = "```bash\nuv run python -m gbi_rag.index\n```\n\nThen reload this page."
FREE_CHAT = "Ask anything about Green Globes NC 2021"
# Written for the demo, not taken from the test questions: a criterion question, a proof question,
# a Wake Tech example question, a points question, and one the documents can't answer.
EXAMPLES = [
    "What does question 6.1.4.1 ask about CO2 sensing?",
    "What proof do I need for a construction waste management plan?",
    "What does Wake Tech's trade partner agreement require on site?",
    "How many points is credit group 2.5.1 Landscaping worth?",
    "What was the Wake Tech building's annual water bill?",
]


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return get_embedder()


@st.cache_resource(show_spinner="Opening index...")
def load_collection():
    return get_collection(config.PIPELINE)


@st.cache_resource(show_spinner="Warming up the language model (first start only)...")
def warm_model() -> bool:
    try:
        warm_up()
        return True
    except LLMNotReadyError:
        return False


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


# --- sidebar ---


def focus_picker(questions: list[dict]) -> dict | None:
    """Sidebar picker: area -> credit group -> question. Returns the picked question or None."""
    st.sidebar.header("Focus on a question (optional)")
    if not questions:
        st.sidebar.caption("The picker needs the v1 index (PIPELINE=v1).")
        return None
    st.sidebar.caption("Leave the area at (any) for free chat. Pick a question to focus answers on it.")
    areas = list(dict.fromkeys(q["area"] for q in questions))
    area = st.sidebar.selectbox("Assessment area", [ANY, *areas], key="area")
    if area == ANY:
        return None
    in_area = [q for q in questions if q["area"] == area]
    groups = {q["group"]: q["group_title"] for q in in_area}
    group = st.sidebar.selectbox("Credit group", [ANY, *groups], key="group",
                                 format_func=lambda g: g if g == ANY else f"{g} {groups[g]}")
    if group == ANY:
        return None
    in_group = {q["question"]: q for q in in_area if q["group"] == group}
    picked = st.sidebar.selectbox("Question", [ANY, *in_group], key="question",
                                  format_func=lambda n: n if n == ANY else f"{n} {in_group[n]['text'][:60]}")
    return None if picked == ANY else in_group[picked]


# --- documents and sources ---


@st.dialog("Document", width="large")
def open_doc(doc_file: str, sorted_path: str = "") -> None:
    path = doc_path(doc_file, sorted_path)
    if not path:
        st.warning(f"`{doc_file}` isn't available in `data/sorted/`.")
        return
    st.caption(f"`{doc_file}`")
    st.markdown(doc_markdown(path))


def show_project_examples(chunk: dict, question: str | None, key: str) -> None:
    ex = project_examples(chunk, question)
    if not ex["available"] and not ex["missing"]:
        st.caption("No Wake Tech documents are linked to this credit group yet.")
        return
    for i, (doc_file, _) in enumerate(ex["available"]):
        col1, col2 = st.columns([5, 1])
        col1.markdown(f"📄 {doc_file.removesuffix('.md').replace('_', ' ')}")
        if col2.button("Open", key=f"{key}-ex-{i}"):
            open_doc(doc_file)
    for name in ex["missing"]:
        st.markdown(f"<span style='color:#666'>⏳ {name} — not available yet</span>", unsafe_allow_html=True)


def manual_chunk_for(question_number: str, sources: list[dict]) -> dict | None:
    return next((c for c in sources if is_manual(c) and c.get("question") == question_number), None)


def show_sources(msg: dict, key: str, debug: bool) -> None:
    sources = msg.get("sources") or []
    if not sources:
        return
    heading = "Sources" if msg.get("status") == "answered" else "Closest sources"
    st.markdown(f"**{heading}**")
    for n, c in enumerate(sources, 1):
        with st.container(border=True):
            col1, col2 = st.columns([6, 1])
            prefix = f"[{n}] " if msg.get("status") == "answered" else ""
            col1.markdown(f"**{prefix}{display_label(c)}**")
            if col2.button("Open doc", key=f"{key}-open-{n}"):
                open_doc(c.get("doc_file", ""), c.get("sorted_path", ""))
            st.markdown("> " + snippet(c, msg["content"]).replace("\n", "  \n> "))
            with st.expander("Full chunk"):
                st.text("\n\n".join(x["text"] for x in c.get("chunks", [c])))
            if debug:
                st.caption(f"score {c.get('score')} = fused {c.get('fused')} + boost {c.get('boost')} · "
                           f"cosine {c.get('cosine')} · dense rank {c.get('dense_rank')} · "
                           f"keyword rank {c.get('keyword_rank')} · `{c.get('id')}`")


def show_answer(msg: dict, key: str, debug: bool, focus: dict | None) -> None:
    st.markdown(msg["content"])
    for caveat in msg.get("caveats", []):
        st.warning(caveat, icon="⚠️")
    show_sources(msg, key, debug)
    # Real project example: the focused question, or the single manual question the answer cites.
    manual_qs = list(dict.fromkeys(c.get("question") for c in msg.get("sources") or [] if is_manual(c)
                                   and c.get("question")))
    if not focus and msg.get("status") == "answered" and len(manual_qs) == 1:
        chunk = manual_chunk_for(manual_qs[0], msg["sources"])
        with st.expander(f"Real project example for {manual_qs[0]}"):
            show_project_examples(chunk, manual_qs[0], key)
    if debug:
        st.caption(f"mode {msg.get('mode')} · {msg.get('latency_s')} s · {msg.get('prompt_tokens')} prompt tokens · "
                   f"{len(msg.get('retrieved') or [])} retrieved")


# --- page ---

st.title("GBI Green Globes assistant")

problem = check_ready()
if problem:
    st.error(problem)
    st.stop()

load_embedder()
questions = load_questions()
focus = focus_picker(questions)
st.sidebar.divider()
debug = st.sidebar.toggle("Debug", help="Show retrieval scores and timing")
model_ready = warm_model()

if focus:
    points = f" · up to {focus['points']} points" if focus["points"] else ""
    st.info(f"**Mode: focused on {focus['question']}** ({focus['area']} · {focus['group']} "
            f"{focus['group_title']}){points}\n\n{focus['text']}\n\nAnswers are boosted toward this question. "
            "Set the area to (any) in the sidebar for free chat.")
    rep = next((c for c in load_collection().get(where={"question": focus["question"]}, include=["metadatas"])
                ["metadatas"]), None)
    if rep:
        with st.expander("Real project example", expanded=False):
            show_project_examples(rep, focus["question"], "focus")
else:
    st.info(f"**Mode: free chat** · {FREE_CHAT}. Answers come only from the GBI NC 2021 manual and the Wake Tech "
            f"project documents, with numbered sources. Model `{config.LLM_MODEL}` runs locally via Ollama.")
if not model_ready:
    st.warning("The language model didn't respond to the warm-up. Answers may fail until Ollama is running.")

if "messages" not in st.session_state:
    st.session_state.messages = []

pending = None
examples_box = st.empty()  # cleared as soon as a question is asked
if not st.session_state.messages:
    with examples_box.container():
        st.markdown("**Try one of these:**")
        cols = st.columns(len(EXAMPLES))
        for col, example in zip(cols, EXAMPLES):
            if col.button(example, key=f"example-{example}", use_container_width=True):
                pending = example

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            show_answer(msg, f"m{i}", debug, focus)
        else:
            st.markdown(msg["content"])

placeholder = f"Ask about {focus['question']}..." if focus else f"{FREE_CHAT}..."
question = st.chat_input(placeholder) or pending
if question:
    examples_box.empty()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            if config.STRUCTURED:
                with st.spinner("Searching the documents and writing an answer..."):
                    result = ask(question, pipeline=config.PIPELINE, focus=focus["question"] if focus else None)
            else:  # plain-text mode streams the answer as it's written
                box, parts = st.empty(), []

                def on_token(piece: str) -> None:
                    parts.append(piece)
                    box.markdown("".join(parts) + " ▌")

                with st.spinner("Searching the documents..."):
                    result = ask(question, pipeline=config.PIPELINE, focus=focus["question"] if focus else None,
                                 on_token=on_token)
                box.empty()
        except (IndexNotReadyError, LLMNotReadyError) as e:
            load_collection.clear()
            st.error(str(e))
            st.stop()
        msg = {"role": "assistant", "content": result["answer"], "caveats": result["caveats"],
               "sources": result["sources"] if result["status"] == "answered" else result["used"][:3],
               "status": result["status"], "mode": result["mode"], "latency_s": result["latency_s"],
               "prompt_tokens": result["prompt_tokens"], "retrieved": result["retrieved"]}
        show_answer(msg, f"m{len(st.session_state.messages)}", debug, focus)
    st.session_state.messages.append(msg)
