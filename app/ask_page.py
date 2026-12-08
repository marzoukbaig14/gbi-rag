"""Ask page: free chat about NC 2021, with an optional question focus (ADR 0004-0006)."""

import streamlit as st
import ui

from gbi_rag import config
from gbi_rag.retrieve import criteria_questions

ANY = "(any)"
# Written for the demo, not taken from the test questions: a criterion question, a proof question,
# a Wake Tech example question, a points question, and one the documents can't answer.
EXAMPLES = [
    "What does question 6.1.4.1 ask about CO2 sensing?",
    "What proof do I need for a construction waste management plan?",
    "What does Wake Tech's trade partner agreement require on site?",
    "How many points is credit group 2.5.1 Landscaping worth?",
    "What was the Wake Tech building's annual water bill?",
]


@st.cache_data(show_spinner=False)
def load_questions() -> list[dict]:
    return criteria_questions(config.PIPELINE) if config.PIPELINE == "v1" else []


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


def render() -> None:
    st.title("Ask")
    focus = focus_picker(load_questions())
    st.sidebar.divider()
    debug = st.sidebar.toggle("Debug", help="Show retrieval scores, the rewritten search query and timing",
                              key="debug")

    if focus:
        points = f" · up to {focus['points']} points" if focus["points"] else ""
        st.info(f"**Mode: focused on {focus['question']}** ({focus['area']} · {focus['group']} "
                f"{focus['group_title']}){points}\n\n{focus['text']}\n\nAnswers are boosted toward this question. "
                "Set the area to (any) in the sidebar for free chat.")
        rep = next((c for c in ui.load_collection().get(where={"question": focus["question"]},
                                                         include=["metadatas"])["metadatas"]), None)
        if rep:
            ui.project_example_row(rep, focus["question"], "focus")
    else:
        st.info(f"**Mode: free chat** · {ui.FREE_CHAT}. Answers come only from the GBI NC 2021 manual and the "
                f"Wake Tech project documents, with numbered sources. Follow-up questions use the conversation. "
                f"Model `{config.LLM_MODEL}` runs locally via Ollama.")

    messages = st.session_state.setdefault("ask_messages", [])
    pending = None
    examples_box = st.empty()  # cleared as soon as a question is asked
    if not messages:
        with examples_box.container():
            st.markdown("**Try one of these:**")
            cols = st.columns(len(EXAMPLES))
            for col, example in zip(cols, EXAMPLES):
                if col.button(example, key=f"example-{example}", use_container_width=True):
                    pending = example
    if messages and st.sidebar.button("Clear conversation"):
        messages.clear()
        st.rerun()

    ui.render_messages(messages, "ask", debug, focus["question"] if focus else None)
    placeholder = f"Ask about {focus['question']}..." if focus else f"{ui.FREE_CHAT}..."
    question = st.chat_input(placeholder, key="ask_input") or pending
    if question:
        examples_box.empty()
        ui.answer_into(messages, question, focus["question"] if focus else None, debug, "ask")
