"""Evidence pre-check in the Workspace question card (ADR 0006)."""

import pandas as pd
import streamlit as st

from gbi_rag import config, evidence
from gbi_rag import questionnaire as qn
from gbi_rag import workspace as ws
from gbi_rag.present import doc_markdown, doc_path

BADGE = {evidence.COMPLETE: ("green", "🟢"), evidence.GAPS: ("orange", "🟡"), evidence.MISMATCH: ("red", "🔴"),
         evidence.FAILED: ("gray", "⚪"), "attached": ("blue", "📎")}
STATUS_ICON = {"found": "✅", "missing": "❌", "unclear": "❔"}


def badge(verdict: str) -> None:
    color, icon = BADGE.get(verdict, ("gray", "•"))
    st.badge(verdict, icon=icon, color=color)


def run_check(q: qn.Questionnaire, item: qn.Item, name: str, text: str) -> dict:
    with st.spinner(f"Pre-checking {name} against {item.number.replace('~', ' ')} (local model)..."):
        return evidence.check(item, name, text, q.items.get(item.parent) if item.parent else None)


def show_result(result: dict) -> None:
    badge(result.get("verdict") or "attached")
    if result.get("summary"):
        st.caption(result["summary"])
    reqs = result.get("requirements") or []
    if reqs:
        st.dataframe(pd.DataFrame([{"": STATUS_ICON.get(r["status"], ""), "Requirement": r["requirement"],
                                    "Status": r["status"], "Quote from the upload": r["quote"], "Where": r["where"]}
                                   for r in reqs]), hide_index=True, width="stretch")
    if result.get("failed_quotes"):
        st.caption(f"{len(result['failed_quotes'])} quote(s) from the model weren't found in the document, so those "
                   "items are marked unclear.")


def render(q: qn.Questionnaire, item: qn.Item, p: ws.Project, persist) -> None:
    if not item.scored:
        return
    results = p.evidence.setdefault(item.number, [])
    with st.expander(f"Attach evidence ({len(results)})" if results else "Attach evidence",
                     expanded=bool(results)):
        st.caption(f"{evidence.NOTE} The file's text is read in memory only: it isn't saved or added to the "
                   "search index. Only the result is kept with the project.")
        for i, r in enumerate(results):
            with st.container(border=True):
                head, act = st.columns([5, 2])
                head.markdown(f"**{r['file']}**" + (" · Wake Tech demo document" if r.get("source") == "demo" else ""))
                if not r.get("verdict") and r.get("source") == "demo":
                    if act.button("Check", key=f"ev-check-{p.slug}-{item.number}-{i}", width="stretch"):
                        path = doc_path(r["file"], r.get("sorted_path", ""))
                        if path:
                            out = run_check(q, item, r["file"], doc_markdown(path))
                            results[i] = {**r, **out}
                            persist()
                            st.rerun()
                        st.warning(f"`{r['file']}` isn't available in `data/sorted/`.")
                elif act.button("Remove", key=f"ev-del-{p.slug}-{item.number}-{i}", type="tertiary"):
                    results.pop(i)
                    persist()
                    st.rerun()
                show_result(r)
        upload = st.file_uploader(f"Upload a document for {item.number.replace('~', ' ')}",
                                  type=list(evidence.TYPES), key=f"ev-up-{p.slug}-{item.number}",
                                  help=f"PDF, Word, Markdown or text, up to {config.EVIDENCE_MAX_MB:g} MB.")
        if upload is not None and st.button("Check this document", key=f"ev-go-{p.slug}-{item.number}",
                                            type="primary"):
            try:
                text = evidence.extract_text(upload.name, upload.getvalue())
            except evidence.EvidenceError as e:
                st.error(str(e))
                return
            results.append(run_check(q, item, upload.name, text))
            persist()
            st.rerun()
