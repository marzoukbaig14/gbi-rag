"""The Wake Tech demo project for the Workspace (ADR 0006).

Built at runtime from two things under data/ (never committed):
- data/reference/demo_prefill.json: answers the Wake Tech documents state clearly, each with the
  reason and source. Everything else is left blank.
- the manual's links from each credit group to converted Wake Tech documents (data/sorted/), which
  are attached as evidence to the question their file name starts with.

A report of what was pre-filled and attached is written to data/reports/demo-prefill.md.
"""

from __future__ import annotations

import json
import re

from gbi_rag import config
from gbi_rag import questionnaire as qn
from gbi_rag import workspace as ws
from gbi_rag.present import catalog_paths, doc_path

PREFILL = config.ROOT / "data" / "reference" / "demo_prefill.json"
REPORT = config.ROOT / "data" / "reports" / "demo-prefill.md"
DEFAULT_NAME = "Wake Tech demo project"


def available() -> bool:
    """The demo needs the sorted Wake Tech docs (and uses the pre-fill file if present)."""
    return bool(catalog_paths()) and config.SORTED_DIR.exists()


def load_prefill() -> dict:
    return json.loads(PREFILL.read_text()) if PREFILL.exists() else {}


def _leading_number(doc_file: str) -> str:
    m = re.match(r"(\d+(?:\.\d+[A-Z]?)*)", doc_file)
    return m.group(1) if m else ""


def attach_target(q: qn.Questionnaire, group: qn.Group, doc_file: str) -> str | None:
    """The scored question a linked doc belongs to: its leading number, or the nearest scored ancestor,
    or the group's first scored question."""
    n = _leading_number(doc_file)
    while n and n.count(".") >= 2:
        if n in q.items and q.items[n].scored and q.items[n].group == group.number:
            return n
        kids = [i for i in group.items if i.scored and qn.is_child(i.number, n)]
        if n in q.items and kids:
            return kids[0].number
        n = n.rsplit(".", 1)[0]
    first = next((i for i in group.items if i.scored and not i.condition), None) or \
        next((i for i in group.items if i.scored), None)
    return first.number if first else None


def resolve(q: qn.Questionnaire, ref: str, answer: str) -> str | None:
    """The exact option label for a pre-fill answer, or None if it doesn't match the parsed options."""
    match = qn.match_option(answer, q.choices(ref))
    return match.label if match else None


def build_project(q: qn.Questionnaire) -> ws.Project:
    pre = load_prefill()
    p = ws.Project(pre.get("name", DEFAULT_NAME), demo=True)
    lines = [f"# Demo project pre-fill: {p.name}", "", "## Answers pre-filled", ""]
    for ref, entry in (pre.get("answers") or {}).items():
        label = resolve(q, ref, entry.get("answer", ""))
        if label:
            p.answers[ref] = label
            p.notes[ref] = f"Pre-filled for the demo: {entry.get('why', '')}"
            lines.append(f"- **{ref}** = {label}. {entry.get('why', '')}")
        else:
            lines.append(f"- **{ref}**: skipped, '{entry.get('answer')}' doesn't match a parsed option.")
    lines += ["", "## Not pre-filled", ""] + [f"- **{k}**: {v}" for k, v in (pre.get("not_prefilled") or {}).items()]
    lines += ["", "## Evidence attached (linked from the manual)", ""]
    paths = catalog_paths()
    for g in q.groups.values():
        for doc_file in g.linked_docs:
            if not doc_path(doc_file):
                continue
            target = attach_target(q, g, doc_file)
            if not target:
                continue
            p.evidence.setdefault(target, []).append(
                {"file": doc_file, "source": "demo", "sorted_path": paths.get(doc_file, ""), "verdict": ""})
            lines.append(f"- {target}: `{doc_file}`")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    return p
