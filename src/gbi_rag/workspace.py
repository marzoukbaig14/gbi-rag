"""Questionnaire workspace projects: answers, evidence results, save/load and exports (ADR 0006).

A project is a small JSON file under data/projects/ (gitignored). It holds the project's answers
and evidence pre-check results, never the uploaded files themselves, and it is never indexed.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from gbi_rag import config
from gbi_rag import questionnaire as qn

PROGRAM = "Green Globes for New Construction 2021 (NC 2021)"
EVIDENCE_NOTE = "Pre-check only. Not an official Green Globes assessment."
SCORE_NOTE = "Estimate, not an official rating."


@dataclass
class Project:
    name: str
    program: str = PROGRAM
    answers: dict[str, str] = field(default_factory=dict)  # item or group number -> option label or points
    notes: dict[str, str] = field(default_factory=dict)
    evidence: dict[str, list[dict]] = field(default_factory=dict)  # item number -> pre-check results
    demo: bool = False
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated: str = ""

    @property
    def slug(self) -> str:
        return slugify(self.name)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "project"


def project_path(slug: str, root: Path | None = None) -> Path:
    return (root or config.PROJECTS_DIR) / f"{slugify(slug)}.json"


def save(project: Project, root: Path | None = None) -> Path:
    project.updated = datetime.now().isoformat(timespec="seconds")
    path = project_path(project.slug, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(project), indent=2, ensure_ascii=False))
    return path


def load(slug: str, root: Path | None = None) -> Project:
    data = json.loads(project_path(slug, root).read_text())
    known = Project.__dataclass_fields__
    return Project(**{k: v for k, v in data.items() if k in known})


def delete(slug: str, root: Path | None = None) -> None:
    path = project_path(slug, root)
    if path.exists():
        path.unlink()


def list_projects(root: Path | None = None) -> list[tuple[str, str]]:
    """[(slug, name)], most recently updated first."""
    folder = root or config.PROJECTS_DIR
    out = []
    for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            out.append((path.stem, json.loads(path.read_text()).get("name", path.stem)))
        except (json.JSONDecodeError, OSError):
            continue
    return out


# --- status per question ---


def answer_label(item: qn.Item, answer: str | None) -> str:
    opt = qn.picked_option(item, answer)
    if opt is None:
        return ""
    return f"{opt.label} ({opt.points:g} of {opt.max:g})" if opt.max else f"{opt.label} (not applicable)"


def evidence_status(project: Project, number: str) -> str:
    """The latest pre-check verdict for a question, or '' if none."""
    results = project.evidence.get(number) or []
    checked = [r for r in results if r.get("verdict")]
    return checked[-1]["verdict"] if checked else ("attached" if results else "")


def area_progress(q: qn.Questionnaire, project: Project) -> dict[str, dict]:
    """Per area: visible and answered questions, and pre-check verdict counts."""
    out = {a: {"visible": 0, "answered": 0, "evidence": {}} for a in q.areas()}
    for item in qn.visible_items(q, project.answers):
        if not item.scored:
            continue
        row = out[item.area]
        row["visible"] += 1
        row["answered"] += item.number in project.answers and project.answers[item.number] != ""
        status = evidence_status(project, item.number)
        if status:
            row["evidence"][status] = row["evidence"].get(status, 0) + 1
    for g in q.groups.values():  # an open group path choice counts as a question to answer
        if g.selector:
            out[g.area]["visible"] += 1
            out[g.area]["answered"] += bool(project.answers.get(g.number))
    return out


def rows(q: qn.Questionnaire, project: Project) -> list[dict]:
    """One row per visible scored question, for the All questions table and the CSV export."""
    out = []
    for item in qn.visible_items(q, project.answers):
        if not item.scored:
            continue
        opt = qn.picked_option(item, project.answers.get(item.number))
        status = "unanswered" if opt is None else ("N/A" if opt.max == 0 else "answered")
        out.append({
            "number": item.number.replace("~", " "), "area": item.area, "credit group": item.group,
            "question": item.text, "max points": item.max_points, "answer": opt.label if opt else "",
            "points earned": opt.points if opt else None, "points applicable": opt.max if opt else item.max_points,
            "status": status, "evidence": evidence_status(project, item.number),
            "recommended documents": "; ".join(item.recommended),
        })
    return out


def export_csv(q: qn.Questionnaire, project: Project) -> str:
    data = rows(q, project)
    buf = io.StringIO()
    if data:
        w = csv.DictWriter(buf, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    return buf.getvalue()


def export_markdown(q: qn.Questionnaire, project: Project) -> str:
    """A readable project summary: score estimate per area, then each answered question."""
    s = qn.score(q, project.answers)
    total = s["total"]
    lines = [f"# {project.name}", "", f"{project.program}", "",
             f"**Score estimate:** {total.earned:g} of {total.applicable:g} applicable points ({total.percent}%), "
             f"projected **{s['rating']}**. {SCORE_NOTE}", "",
             f"Answered {total.answered} of {total.visible} visible questions; on answered questions only: "
             f"{total.answered_percent}%.", "", "| Area | Earned | Applicable | % |", "|---|---|---|---|"]
    for area, a in s["areas"].items():
        lines.append(f"| {area} | {a.earned:g} | {a.applicable:g} | {a.percent}% |")
    paths = [(ref, project.answers[ref]) for ref, _ in qn.path_choices(q) if project.answers.get(ref)]
    if paths:
        lines += ["", "## Path choices", ""] + [f"- {ref}: {label}" for ref, label in paths]
    lines += ["", "## Answers", ""]
    for r in rows(q, project):
        if r["status"] == "unanswered":
            continue
        ev = f" · evidence: {r['evidence']}" if r["evidence"] else ""
        lines.append(f"- **{r['number']}** {r['answer']} ({r['points earned']:g} of {r['points applicable']:g}){ev}")
    if any(project.evidence.values()):
        lines += ["", f"Evidence results: {EVIDENCE_NOTE}"]
    return "\n".join(lines) + "\n"
