"""Shared Streamlit pieces: readiness checks, compact sources, the source dialog and the assistant chat.

Used by the Ask page and the Workspace's assistant panel (ADR 0005, 0006).
"""

import streamlit as st

from gbi_rag import config
from gbi_rag.generate import LLMNotReadyError, ask, warm_up
from gbi_rag.index import get_embedder
from gbi_rag.present import display_label, doc_markdown, doc_path, is_manual, project_examples, snippet
from gbi_rag.retrieve import IndexNotReadyError, get_collection

BUILD_HINT = "```bash\nuv run python -m gbi_rag.index\n```\n\nThen reload this page."
FREE_CHAT = "Ask anything about Green Globes NC 2021"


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


def check_ready() -> str | None:
    """A friendly error message (markdown) if something isn't set up, else None."""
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
        return "**Ollama isn't running.**\n\nStart the Ollama app (or run `ollama serve` in a terminal), then reload."
    if config.LLM_MODEL not in installed:
        return (f"**The model `{config.LLM_MODEL}` isn't installed in Ollama.**\n\n"
                f"```bash\nollama pull {config.LLM_MODEL}\n```\n\nThen reload this page.")
    return None


# --- documents and sources ---


def _short(doc_file: str) -> str:
    return doc_file.removesuffix(".md").replace("_", " ")


@st.dialog("Source", width="large")
def source_dialog(chunk: dict, answer: str = "", key: str = "") -> None:
    """Snippet, source details and the full doc on request."""
    st.markdown(f"**{display_label(chunk)}**")
    text = snippet(chunk, answer) if answer else ""
    if text:
        st.markdown("> " + text.replace("\n", "  \n> "))
    details = {
        "Document": chunk.get("title") or chunk.get("doc_file"),
        "Date": chunk.get("document_date"),
        "Page": chunk.get("page"),
        "Criterion": chunk.get("question") or chunk.get("criterion"),
        "Area": chunk.get("assessment_area"),
        "File": f"`{chunk.get('doc_file')}`" if chunk.get("doc_file") else None,
    }
    st.markdown("  \n".join(f"{k}: {v}" for k, v in details.items() if v not in (None, "")))
    if chunk.get("caveat"):
        st.warning(chunk["caveat"], icon="⚠️")
    doc_dialog_body(chunk.get("doc_file", ""), chunk.get("sorted_path", ""), key=f"src-{key}")


def doc_dialog_body(doc_file: str, sorted_path: str = "", key: str = "") -> None:
    """'Open full doc' toggle inside a dialog (Streamlit allows one dialog at a time)."""
    path = doc_path(doc_file, sorted_path)
    if not path:
        st.caption(f"`{doc_file}` isn't available in `data/sorted/`.")
        return
    if st.toggle("Open full doc", key=f"full-{key}"):
        st.divider()
        st.markdown(doc_markdown(path))


@st.dialog("Document", width="large")
def doc_dialog(doc_file: str, sorted_path: str = "") -> None:
    path = doc_path(doc_file, sorted_path)
    if not path:
        st.warning(f"`{doc_file}` isn't available in `data/sorted/`.")
        return
    st.caption(f"`{doc_file}`")
    st.markdown(doc_markdown(path))


def source_row(msg: dict, key: str) -> None:
    """One compact row of source links under an answer; a refusal gets a single 'closest' line."""
    sources = msg.get("sources") or []
    if not sources:
        return
    answered = msg.get("status") == "answered"
    with st.container(horizontal=True, gap="small"):
        st.caption("Sources:" if answered else "Closest sources:")
        for n, c in enumerate(sources, 1):
            label = f"[{n}] {display_label(c)} ↗" if answered else f"{display_label(c)} ↗"
            if st.button(label, key=f"{key}-src-{n}", type="tertiary"):
                source_dialog(c, msg.get("content", ""), key=f"{key}-{n}")


def project_example_row(chunk: dict, question: str | None, key: str) -> None:
    """'Real project example' as a compact link row: converted docs open, missing ones are listed."""
    ex = project_examples(chunk, question)
    if not ex["available"] and not ex["missing"]:
        return
    with st.container(horizontal=True, gap="small"):
        st.caption("Real project example:")
        for i, (doc_file, _) in enumerate(ex["available"]):
            if st.button(f"📄 {_short(doc_file)} ↗", key=f"{key}-ex-{i}", type="tertiary"):
                doc_dialog(doc_file)
        if ex["missing"]:
            st.caption(f"Not available yet: {', '.join(ex['missing'][:4])}"
                       + (f" and {len(ex['missing']) - 4} more" if len(ex["missing"]) > 4 else ""))


def manual_chunk_for(question_number: str, sources: list[dict]) -> dict | None:
    return next((c for c in sources if is_manual(c) and c.get("question") == question_number), None)


def show_answer(msg: dict, key: str, debug: bool, focus: str | None = None) -> None:
    st.markdown(msg["content"])
    for caveat in msg.get("caveats", []):
        st.warning(caveat, icon="⚠️")
    source_row(msg, key)
    manual_qs = list(dict.fromkeys(c.get("question") for c in msg.get("sources") or []
                                   if is_manual(c) and c.get("question")))
    if not focus and msg.get("status") == "answered" and len(manual_qs) == 1:
        project_example_row(manual_chunk_for(manual_qs[0], msg["sources"]), manual_qs[0], key)
    if debug:
        if msg.get("search_query") and msg.get("search_query") != msg.get("question"):
            st.caption(f"Search query (rewritten from the follow-up): `{msg['search_query']}`")
        st.caption(f"mode {msg.get('mode')} · {msg.get('latency_s')} s · {msg.get('prompt_tokens')} prompt tokens · "
                   f"{len(msg.get('retrieved') or [])} retrieved")
        for c in msg.get("retrieved") or []:
            st.caption(f"score {c.get('score')} = fused {c.get('fused')} + boost {c.get('boost')} · "
                       f"cosine {c.get('cosine')} · `{c.get('id')}`")


# --- the assistant chat (Ask page and Workspace panel) ---


def history_for(messages: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def answer_into(messages: list[dict], question: str, focus: str | None, debug: bool, key: str,
                about: str | None = None) -> None:
    """Ask the pipeline (with the earlier turns as history), show the answer and store it."""
    history = history_for(messages)
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            if config.STRUCTURED:
                with st.spinner("Searching the documents and writing an answer..."):
                    result = ask(question, pipeline=config.PIPELINE, focus=focus, history=history, about=about)
            else:  # plain-text mode streams the answer as it's written
                box, parts = st.empty(), []

                def on_token(piece: str) -> None:
                    parts.append(piece)
                    box.markdown("".join(parts) + " ▌")

                with st.spinner("Searching the documents..."):
                    result = ask(question, pipeline=config.PIPELINE, focus=focus, on_token=on_token, history=history,
                                 about=about)
                box.empty()
        except (IndexNotReadyError, LLMNotReadyError) as e:
            load_collection.clear()
            st.error(str(e))
            st.stop()
        msg = {"role": "assistant", "content": result["answer"], "caveats": result["caveats"],
               "sources": result["sources"] if result["status"] == "answered" else result["used"][:3],
               "status": result["status"], "mode": result["mode"], "latency_s": result["latency_s"],
               "prompt_tokens": result["prompt_tokens"], "retrieved": result["retrieved"],
               "search_query": result.get("search_query"), "question": question}
        show_answer(msg, f"{key}-m{len(messages)}", debug, focus)
    messages.append(msg)


def render_messages(messages: list[dict], key: str, debug: bool, focus: str | None = None) -> None:
    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                show_answer(msg, f"{key}-m{i}", debug, focus)
            else:
                st.markdown(msg["content"])
