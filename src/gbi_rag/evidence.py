"""Evidence pre-check: does an uploaded document support one questionnaire question? (ADR 0006)

- The upload's text is extracted in memory (PDF, docx, md, txt). It is never written to disk and
  never indexed; only the result (file name, verdict, per-requirement findings) is kept.
- Requirements are the question's recommended documents plus the question itself.
- Long uploads are cut into pieces; the pieces most similar to the question are kept until the
  prompt fits the model's context.
- Local Qwen answers with a JSON schema. Code then checks every quote against the upload: a quote
  that isn't in it turns its requirement into "unclear". The verdict is computed in code.

Pre-check only. Not an official Green Globes assessment.
"""

from __future__ import annotations

import io
import json
import re
from datetime import datetime

from gbi_rag import config
from gbi_rag import questionnaire as qn

NOTE = "Pre-check only. Not an official Green Globes assessment."
TYPES = ("pdf", "docx", "md", "txt")
PIECE_CHARS = 1500
EXCERPT_BUDGET_CHARS = 12000  # about 4,000 tokens of upload text, within num_ctx with the rules
COMPLETE, GAPS, MISMATCH, FAILED = "looks complete", "has gaps", "doesn't match this question", "couldn't check"
STATUSES = ("found", "missing", "unclear")

SYSTEM = """You pre-check whether an uploaded document supports one Green Globes NC 2021 questionnaire question.
Judge ONLY from the excerpts of the uploaded document. Do not use outside knowledge.

For each numbered requirement, give:
- status "found" if the excerpts clearly show it, "missing" if they don't, "unclear" if they partly do
- quote: for "found" or "unclear", copy a short passage (at most 25 words) EXACTLY as written in the excerpts;
  for "missing", an empty string
- where: the excerpt label the quote is from, like "page 3" or "part 2"

Also say whether the document is about this question at all (about_this_question). A document about a different
topic is not about this question, even if it is a real project document.
Reply with JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "about_this_question": {"type": "boolean"},
        "requirements": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "integer"}, "status": {"type": "string", "enum": list(STATUSES)},
            "quote": {"type": "string"}, "where": {"type": "string"}},
            "required": ["id", "status", "quote", "where"]}},
        "summary": {"type": "string"},
    },
    "required": ["about_this_question", "requirements", "summary"],
}


class EvidenceError(ValueError):
    """The upload can't be checked (type, size or no text)."""


# --- text ---


def extract_text(name: str, data: bytes, max_mb: float | None = None) -> str:
    """Text of an upload, in memory. PDF pages are marked '[page N]'."""
    limit = (max_mb or config.EVIDENCE_MAX_MB) * 1024 * 1024
    if len(data) > limit:
        raise EvidenceError(f"{name} is {len(data) / 1048576:.1f} MB; the limit is {limit / 1048576:g} MB.")
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in TYPES:
        raise EvidenceError(f"{name}: only {', '.join(TYPES)} files can be checked.")
    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(f"[page {i}]\n{page.extract_text() or ''}" for i, page in enumerate(reader.pages, 1))
    elif ext == "docx":
        import docx

        document = docx.Document(io.BytesIO(data))
        rows = [p.text for p in document.paragraphs]
        for table in document.tables:
            rows += [" | ".join(c.text for c in row.cells) for row in table.rows]
        text = "\n".join(rows)
    else:
        text = data.decode("utf-8", errors="replace")
    if not re.sub(r"\[page \d+\]|\s", "", text):
        raise EvidenceError(f"{name} has no extractable text (a scan?). Upload a text-based file.")
    return text


def pieces(text: str, size: int = PIECE_CHARS) -> list[tuple[str, str]]:
    """[(label, text)]: PDF pages ('page N') or ~size-character parts ('part N'), split at blank lines."""
    if re.search(r"^\[page \d+\]$", text, re.M):
        out = []
        for m in re.finditer(r"^\[page (\d+)\]\n(.*?)(?=^\[page \d+\]$|\Z)", text, re.M | re.S):
            page_text = m.group(2).strip()
            for j, part in enumerate(_split(page_text, size)):
                out.append((f"page {m.group(1)}" + (f" part {j + 1}" if j else ""), part))
        return [p for p in out if p[1]]
    return [(f"part {i}", part) for i, part in enumerate(_split(text, size), 1)]


def _split(text: str, size: int) -> list[str]:
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        while len(para) > size:  # one huge paragraph: hard split
            parts.append(para[:size])
            para = para[size:]
        if len(current) + len(para) + 2 > size and current:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def requirements(item: qn.Item, parent: qn.Item | None = None) -> list[str]:
    """The recommended documents (the parent question's, if a sub-question lists none) plus the question."""
    docs = item.recommended or (parent.recommended if parent else [])
    reqs = [f"Recommended document: {d}" for d in docs]
    return [*reqs, f"Shows the answer to the question: {item.text}"]


def select(parts: list[tuple[str, str]], item: qn.Item, budget: int = EXCERPT_BUDGET_CHARS) -> list[tuple[str, str]]:
    """The parts most similar to the question, its guidance and requirements, within budget, in document order."""
    if sum(len(t) for _, t in parts) <= budget:
        return parts
    from gbi_rag.index import embed_documents
    from gbi_rag.retrieve import embed_query

    query = embed_query(" ".join([item.text, item.guidance[:500], *item.recommended]))
    vectors = embed_documents([t for _, t in parts])
    ranked = sorted(range(len(parts)), key=lambda i: -sum(a * b for a, b in zip(query, vectors[i])))
    keep, used = set(), 0
    for i in ranked:
        if used + len(parts[i][1]) > budget:
            continue
        keep.add(i)
        used += len(parts[i][1])
    return [parts[i] for i in sorted(keep)]


# --- validation (pure) ---


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[^\w%$.]+", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .")


def quote_in(quote: str, text: str) -> bool:
    q = normalize(quote)
    return len(q) >= 8 and q in normalize(text)


def verdict(about: bool, statuses: list[str]) -> str:
    """Computed in code: not about the question -> mismatch; all found -> complete; otherwise gaps
    (an on-topic document that shows nothing yet still has gaps, it isn't a mismatch)."""
    if not about:
        return MISMATCH
    return COMPLETE if all(s == "found" for s in statuses) else GAPS


def validate(reply: dict, reqs: list[str], text: str) -> dict:
    """Check the model's reply against the upload: unknown ids dropped, every quote must be in the text."""
    by_id = {}
    for r in reply.get("requirements") or []:
        try:
            rid = int(r.get("id"))
        except (TypeError, ValueError):
            continue
        if 1 <= rid <= len(reqs) and rid not in by_id:
            by_id[rid] = r
    rows, failed = [], []
    for i, req in enumerate(reqs, 1):
        r = by_id.get(i, {})
        status = r.get("status") if r.get("status") in STATUSES else "unclear"
        quote, where = str(r.get("quote") or "").strip(), str(r.get("where") or "").strip()
        if status in ("found", "unclear") and quote and not quote_in(quote, text):
            failed.append({"requirement": req, "quote": quote})
            status, quote, where = "unclear", "", ""
        elif status == "found" and not quote:
            status = "unclear"
        if status == "missing":
            quote, where = "", ""
        rows.append({"requirement": req, "status": status, "quote": quote, "where": where})
    about = bool(reply.get("about_this_question"))
    return {"verdict": verdict(about, [r["status"] for r in rows]), "about_this_question": about,
            "requirements": rows, "failed_quotes": failed, "summary": str(reply.get("summary") or "")[:400]}


# --- the check ---


def build_prompt(item: qn.Item, reqs: list[str], excerpts: list[tuple[str, str]], file_name: str,
                 parent: qn.Item | None = None) -> str:
    guidance = f"\nAssessment guidance: {item.guidance[:800]}" if item.guidance else ""
    if parent:  # a sub-question's own text can be as short as "Floors/floor coverings"
        guidance = f"\nPart of question {parent.number.replace('~', ' ')}: {parent.text}" + guidance
    numbered = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs, 1))
    body = "\n\n".join(f"[{label}]\n{text}" for label, text in excerpts)
    return (f"Question {item.number.replace('~', ' ')}: {item.text}{guidance}\n\nRequirements:\n{numbered}\n\n"
            f"Uploaded document: {file_name}\nExcerpts:\n{body}")


def check(item: qn.Item, file_name: str, text: str, parent: qn.Item | None = None) -> dict:
    """Pre-check one upload against one question (and its parent question, for a sub-question).
    Returns the validated result (see validate)."""
    from gbi_rag.generate import _chat

    reqs = requirements(item, parent)
    excerpts = select(pieces(text), item)
    user = build_prompt(item, reqs, excerpts, file_name, parent)
    reply, raw = None, ""
    for attempt in range(2):
        followup = [{"role": "assistant", "content": raw},
                    {"role": "user", "content": "That was not valid JSON for the schema. Reply with only the JSON."}]
        raw, _ = _chat(SYSTEM, user, schema=SCHEMA, followup=followup if attempt else None)
        try:
            reply = json.loads(raw)
            break
        except json.JSONDecodeError:
            reply = None
    base = {"file": file_name, "chars": len(text), "excerpts": [label for label, _ in excerpts],
            "checked_at": datetime.now().isoformat(timespec="seconds"), "note": NOTE}
    if not isinstance(reply, dict):
        return {**base, "verdict": FAILED, "requirements": [], "failed_quotes": [], "summary": "",
                "about_this_question": False}
    return {**base, **validate(reply, reqs, text)}
