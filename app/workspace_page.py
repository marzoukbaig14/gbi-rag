"""Workspace page: a mock NC 2021 questionnaire built from the parsed manual (ADR 0006).

Project setup (name, program, path choices), area -> credit group -> question navigation with
progress, answer options with points, a live score estimate, an assistant panel focused on the
current question, save/load as JSON under data/projects/, CSV/Markdown export and an All questions
table. Nothing here is indexed.
"""

import pandas as pd
import streamlit as st
import ui

from gbi_rag import questionnaire as qn
from gbi_rag import workspace as ws

NOT_CHOSEN = "(not chosen)"
NEW = "➕ New project"
STATUS_ICON = {"answered": "✅", "N/A": "➖", "unanswered": "⬜"}
EVIDENCE_ICON = {"looks complete": "🟢", "has gaps": "🟡", "doesn't match this question": "🔴", "attached": "📎",
                 "couldn't check": "⚪"}


@st.cache_resource(show_spinner="Reading the NC 2021 questionnaire from the manual...")
def questionnaire() -> qn.Questionnaire:
    return qn.load()


@st.cache_data(show_spinner=False)
def parsed_max(group_number: str) -> float:
    q = questionnaire()
    return qn.max_for_group(q, q.groups[group_number])


def project() -> ws.Project:
    if "project" not in st.session_state:
        st.session_state.project = ws.Project("Untitled project")
    return st.session_state.project


def persist() -> None:
    """Save after every change, once the project has a real name."""
    p = project()
    if p.name and p.name != "Untitled project":
        ws.save(p)


def set_answer(number: str, value) -> None:
    p = project()
    if value in (None, "", NOT_CHOSEN):
        p.answers.pop(number, None)
    else:
        p.answers[number] = str(value)
    persist()


def item_status(item: qn.Item, p: ws.Project) -> str:
    opt = qn.picked_option(item, p.answers.get(item.number))
    return "unanswered" if opt is None else ("N/A" if opt.max == 0 else "answered")


def focus_for(q: qn.Questionnaire, item: qn.Item) -> str:
    """The question number the assistant boosts: the top ### question (the index has one chunk per
    ### question), or the credit group if the converted text lost the question's number."""
    while item.parent and item.parent in q.items:
        item = q.items[item.parent]
    return item.group if item.flagged else item.number


# --- sidebar: projects ---


def project_sidebar(q: qn.Questionnaire) -> None:
    st.sidebar.header("Project")
    saved = ws.list_projects()
    names = {slug: name for slug, name in saved}
    current = project()
    options = [NEW, *names]
    index = options.index(current.slug) if current.slug in names else 0
    choice = st.sidebar.selectbox("Open project", options, index=index, key="ws_open",
                                  format_func=lambda s: s if s == NEW else names[s])
    if choice != NEW and choice != current.slug:
        st.session_state.project = ws.load(choice)
        st.session_state.pop("ws_area", None)
        st.rerun()
    if choice == NEW:
        with st.sidebar.form("new_project", clear_on_submit=True, border=False):
            name = st.text_input("New project name", placeholder="e.g. Library renovation")
            if st.form_submit_button("Create project", width="stretch") and name.strip():
                st.session_state.project = ws.Project(name.strip())
                ws.save(st.session_state.project)
                st.rerun()
    demo_button()
    p = project()
    st.sidebar.download_button("Export CSV", ws.export_csv(q, p), f"{p.slug}.csv", "text/csv",
                               width="stretch")
    st.sidebar.download_button("Export summary (Markdown)", ws.export_markdown(q, p), f"{p.slug}.md",
                               "text/markdown", width="stretch")
    if p.slug in names and st.sidebar.button("Delete this project", width="stretch"):
        ws.delete(p.slug)
        st.session_state.project = ws.Project("Untitled project")
        st.rerun()
    st.sidebar.caption("Projects are saved as JSON in `data/projects/` on this computer. They are never indexed.")


def demo_button() -> None:
    """Load the Wake Tech demo project (ADR 0006); hidden if the demo module or its files are missing."""
    try:
        from gbi_rag import demo
    except ImportError:
        return
    if not demo.available():
        return
    if not demo.PREFILL.exists():
        st.sidebar.caption("No `data/reference/demo_prefill.json` (from the team's shared copy): the demo project "
                           "gets its evidence but no pre-filled answers.")
    if st.sidebar.button("Load Wake Tech demo project", width="stretch", type="primary"):
        with st.spinner("Building the demo project from the Wake Tech documents..."):
            st.session_state.project = demo.build_project(questionnaire())
            ws.save(st.session_state.project)
        st.session_state.pop("ws_area", None)
        st.rerun()


# --- score ---


def score_header(q: qn.Questionnaire, p: ws.Project) -> None:
    s = qn.score(q, p.answers)
    t = s["total"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score estimate", f"{t.percent}%", help="Earned ÷ applicable points. Unanswered questions stay "
              "applicable; N/A takes a question out (ADR 0006).")
    c2.metric("Points", f"{t.earned:g} / {t.applicable:g}")
    c3.metric("Projected rating", s["rating"].replace(" Green Globes", " Globes"))
    c4.metric("Answered", f"{t.answered} / {t.visible}")
    st.caption(f"**{ws.SCORE_NOTE}** On answered questions only: {t.answered_percent}% "
               f"({s['answered_rating']}). Levels: 35% One, 55% Two, 70% Three, 85% Four Green Globes.")
    with st.expander("Score by area"):
        prog = ws.area_progress(q, p)
        st.dataframe(pd.DataFrame([{
            "Area": a, "Earned": x.earned, "Applicable": x.applicable, "%": x.percent,
            "Answered": f"{prog[a]['answered']}/{prog[a]['visible']}",
            "Evidence": " ".join(f"{EVIDENCE_ICON.get(k, '')}{v}" for k, v in prog[a]["evidence"].items())}
            for a, x in s["areas"].items()]), hide_index=True, width="stretch")


# --- questionnaire tab ---


def group_label(q: qn.Questionnaire, g: qn.Group, p: ws.Project) -> str:
    items = [i for i in qn.visible_items(q, p.answers, g.number) if i.scored]
    done = sum(item_status(i, p) != "unanswered" for i in items)
    return f"{g.number} {g.title} · {done}/{len(items)}"


def question_list(q: qn.Questionnaire, g: qn.Group, p: ws.Project) -> list[qn.Item]:
    return [i for i in qn.visible_items(q, p.answers, g.number) if i.scored or i.is_container]


def item_label(item: qn.Item, p: ws.Project) -> str:
    icon = "📂" if item.is_container and not item.scored else STATUS_ICON[item_status(item, p)]
    ev = EVIDENCE_ICON.get(ws.evidence_status(p, item.number), "")
    indent = "  ↳ " if item.level == 4 or item.parent else ""
    return f"{icon}{ev} {indent}{item.number.replace('~', ' ')} · {item.text[:70]}"


def path_selector(ref: str, options: list[qn.Option], title: str, p: ws.Project, key: str) -> None:
    labels = [NOT_CHOSEN, *[o.label for o in options]]
    current = p.answers.get(ref, NOT_CHOSEN)
    st.selectbox(title, labels, index=labels.index(current) if current in labels else 0, key=key,
                 on_change=lambda: set_answer(ref, st.session_state[key]))


def answer_widget(item: qn.Item, p: ws.Project) -> None:
    key = f"ans-{p.slug}-{item.number}"
    if item.options:
        labels = [o.label for o in item.options]

        def fmt(label: str) -> str:
            o = next(x for x in item.options if x.label == label)
            return f"{label} · not applicable" if o.max == 0 and o.is_na else f"{label} · {o.points:g} pts"

        current = p.answers.get(item.number)
        st.radio("Answer", labels, index=labels.index(current) if current in labels else None, key=key,
                 format_func=fmt, on_change=lambda: set_answer(item.number, st.session_state[key]))
        if current and st.button("Clear answer", key=f"clear-{key}", type="tertiary"):
            set_answer(item.number, None)
            st.session_state.pop(key, None)
            st.rerun()
    elif item.manual_max is not None:
        st.caption("The options for this question didn't survive the manual's conversion to text. Enter the points "
                   "you expect, from the manual's scoring.")
        current = p.answers.get(item.number)
        st.number_input(f"Points (0 to {item.manual_max:g})", 0.0, float(item.manual_max),
                        value=float(current) if current else None, step=1.0, key=key,
                        on_change=lambda: set_answer(item.number, st.session_state[key]))


def question_card(q: qn.Questionnaire, item: qn.Item, p: ws.Project) -> None:
    g = q.groups[item.group]
    with st.container(border=True):
        pts = ("answer its sub-questions" if not item.scored else
               f"up to {item.max_points:g} points" if item.max_points else "no points: information for the assessor")
        st.markdown(f"#### {item.number.replace('~', ' ')}  \n{g.area} · {g.number} {g.title} · {pts}")
        if item.flagged:
            st.caption("This question's number was lost when the manual was converted to text.")
        st.markdown(item.text or "_(no question text in the converted manual)_")
        if item.is_container and not item.scored:
            kids = [i for i in question_list(q, g, p) if i.parent == item.number]
            st.caption(f"{len(kids)} sub-questions below carry the points.")
        answer_widget(item, p)
        if item.recommended:
            st.markdown("**Recommended documents**\n" + "\n".join(f"- {d}" for d in item.recommended))
        if item.guidance:
            with st.expander("Assessment guidance"):
                st.markdown(item.guidance)
        linked = {"linked_docs": "; ".join(g.linked_docs), "linked_missing": "; ".join(g.linked_missing)}
        ui.project_example_row(linked, item.number, f"ws-{item.number}")
        evidence_section(item, p)


def evidence_section(item: qn.Item, p: ws.Project) -> None:
    """Evidence pre-check (P3); a no-op until the evidence module exists."""
    try:
        import evidence_ui
    except ImportError:
        return
    evidence_ui.render(questionnaire(), item, p, persist)


def assistant_panel(q: qn.Questionnaire, item: qn.Item, debug: bool) -> None:
    focus = focus_for(q, item)
    st.markdown(f"**Assistant** · focused on {focus}")
    chats = st.session_state.setdefault("ws_chats", {})
    messages = chats.setdefault(focus, [])
    box = st.container(height=520)
    with box:
        if not messages:
            st.caption("Ask anything about this question: what it asks, what proof it needs, or what Wake Tech did. "
                       "Answers cite the manual and the Wake Tech documents.")
        ui.render_messages(messages, f"ws-{focus}", debug, focus)
    question = st.chat_input(f"Ask about {focus}...", key=f"ws-chat-{focus}")
    if question:
        with box:
            ui.answer_into(messages, question, focus, debug, f"ws-{focus}",
                           about=item.group if item.flagged else item.number)


def questionnaire_tab(q: qn.Questionnaire, p: ws.Project, debug: bool) -> None:
    prog = ws.area_progress(q, p)
    areas = q.areas()

    def area_fmt(a: str) -> str:
        ev = " ".join(f"{EVIDENCE_ICON.get(k, '')}{v}" for k, v in prog[a]["evidence"].items())
        return f"{a} · {prog[a]['answered']}/{prog[a]['visible']}" + (f" · {ev}" if ev else "")

    main, side = st.columns([3, 2], gap="large")
    with main:
        c1, c2 = st.columns(2)
        area = c1.selectbox("Assessment area", areas, key="ws_area", format_func=area_fmt)
        groups = q.groups_in(area)
        gnum = c2.selectbox("Credit group", [g.number for g in groups], key=f"ws_group_{area}",
                            format_func=lambda n: group_label(q, q.groups[n], p))
        g = q.groups[gnum]
        best = parsed_max(g.number)
        if g.points_available and best + 0.5 < g.points_available:
            st.caption(f"⚠️ Parsed {best:g} of {g.points_available:g} points for this group: some options may be "
                       "missing from the converted manual text.")
        if g.selector:
            path_selector(g.number, g.selector, f"Path for {g.number} {g.title}", p, f"path-{p.slug}-{g.number}")
        items = question_list(q, g, p)
        if not items:
            st.info("Choose a path above to see this group's questions." if g.selector else "No questions to show.")
            return
        numbers = [i.number for i in items]
        qkey = f"ws_q_{p.slug}_{gnum}"
        if st.session_state.get(qkey) not in numbers:
            st.session_state[qkey] = next((n for n in numbers if q.items[n].scored), numbers[0])
        st.radio("Question", numbers, key=qkey, format_func=lambda n: item_label(q.items[n], p),
                 label_visibility="collapsed")
        item = q.items[st.session_state[qkey]]
        question_card(q, item, p)
        i = numbers.index(item.number)
        b1, b2 = st.columns(2)
        if b1.button("← Previous", disabled=i == 0, width="stretch"):
            st.session_state[qkey] = numbers[i - 1]
            st.rerun()
        if b2.button("Next →", disabled=i == len(numbers) - 1, width="stretch"):
            st.session_state[qkey] = numbers[i + 1]
            st.rerun()
    with side:
        assistant_panel(q, item, debug)


# --- setup and table tabs ---


def setup_tab(q: qn.Questionnaire, p: ws.Project) -> None:
    name = st.text_input("Project name", p.name, key=f"name-{p.slug}")
    if name.strip() and name.strip() != p.name:
        old = p.slug
        p.name = name.strip()
        ws.save(p)
        if old != p.slug:
            ws.delete(old)
        st.rerun()
    st.text_input("Program", ws.PROGRAM, disabled=True)
    st.markdown("**Path choices.** These decide which questions are shown, as the manual's \"only visible if\" "
                "conditions say. Questions behind a path stay hidden until it is chosen.")
    by_area: dict[str, list] = {}
    for ref, options in qn.path_choices(q):
        group = q.groups.get(ref) or q.groups.get(q.items[ref].group if ref in q.items else "")
        if group:
            by_area.setdefault(group.area, []).append((ref, options, group))
    for area in q.areas():
        if area not in by_area:
            continue
        with st.expander(f"{area} · {sum(1 for r, _, _ in by_area[area] if p.answers.get(r))}/{len(by_area[area])} "
                         "chosen"):
            for ref, options, group in by_area[area]:
                title = f"{ref} · {group.title}" if ref == group.number else f"{ref} · {q.items[ref].text[:80]}"
                path_selector(ref, options, title, p, f"setup-{p.slug}-{ref}")


def table_tab(q: qn.Questionnaire, p: ws.Project) -> None:
    rows = pd.DataFrame(ws.rows(q, p))
    if rows.empty:
        st.info("No visible questions yet.")
        return
    c1, c2, c3 = st.columns([2, 2, 3])
    areas = c1.multiselect("Area", q.areas(), key="tbl_area")
    status = c2.multiselect("Status", ["answered", "unanswered", "N/A"], key="tbl_status")
    text = c3.text_input("Search question text", key="tbl_text")
    view = rows
    if areas:
        view = view[view["area"].isin(areas)]
    if status:
        view = view[view["status"].isin(status)]
    if text:
        view = view[view["question"].str.contains(text, case=False, regex=False)]
    st.caption(f"{len(view)} of {len(rows)} visible questions. Hidden questions (paths not chosen) aren't listed.")
    st.dataframe(view, hide_index=True, width="stretch", height=520)
    st.download_button("Export these rows as CSV", view.to_csv(index=False), f"{p.slug}-questions.csv", "text/csv")


def render() -> None:
    q = questionnaire()
    project_sidebar(q)
    st.sidebar.divider()
    debug = st.sidebar.toggle("Debug", help="Show retrieval scores, the rewritten search query and timing",
                              key="debug")
    p = project()
    st.title(f"Workspace · {p.name}")
    st.caption(f"{p.program} · a mock of the Green Globes questionnaire, built from the NC 2021 manual."
               + (" Demo project: answers pre-filled only where the Wake Tech documents state them." if p.demo else ""))
    score_header(q, p)
    t1, t2, t3 = st.tabs(["Questionnaire", "Project setup", "All questions"])
    with t1:
        questionnaire_tab(q, p, debug)
    with t2:
        setup_tab(q, p)
    with t3:
        table_tab(q, p)
