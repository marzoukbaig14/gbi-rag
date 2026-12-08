"""How sources are shown to people: short labels, answer-relevant snippets, linked project docs (ADR 0005).

Used by the v1 prompt (labels), the app and the CLI. No LLM calls here.
"""

import csv
import re
from functools import lru_cache
from pathlib import Path

from gbi_rag import config, textfix

WORD_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be", "by", "with",
    "that", "this", "it", "as", "at", "from", "does", "do", "what", "which", "how", "if", "not", "no", "yes", "can",
}
SNIPPET_LINES = 3
SNIPPET_CHARS = 320


def is_manual(chunk: dict) -> bool:
    return chunk.get("collection") == "nc2021-criteria"


def display_label(chunk: dict) -> str:
    """'NC 2021 Manual · 6.2.1.1 · Indoor Environment', or '<title> · <date> · p.N' for project evidence."""
    if is_manual(chunk):
        where = chunk.get("question") or chunk.get("criterion") or ""
        where = "" if where == "general" else where
        return " · ".join(x for x in ("NC 2021 Manual", where, chunk.get("assessment_area", "")) if x)
    parts = [chunk.get("title") or chunk.get("source_file") or chunk.get("doc_file", "")]
    if chunk.get("document_date"):
        parts.append(chunk["document_date"])
    if chunk.get("page") not in (None, ""):
        parts.append(f"p.{chunk['page']}")
    return " · ".join(parts)


def body(chunk: dict) -> str:
    """Chunk text without the 'title | criterion | section' prefix line."""
    text = chunk.get("text", "")
    return text.split("\n\n", 1)[1] if " | " in text.split("\n", 1)[0] and "\n\n" in text else text


def _words(text: str) -> set[str]:
    return {w for w in WORD_RE.findall(text.lower()) if w not in STOP and len(w) > 1}


def snippet(chunk: dict, answer: str, lines: int = SNIPPET_LINES, max_chars: int = SNIPPET_CHARS) -> str:
    """The run of up to `lines` non-empty lines of the chunk sharing the most words with the answer."""
    rows = [r.strip() for r in body(chunk).splitlines() if r.strip() and not set(r.strip()) <= set("|-: ")]
    if not rows:
        return ""
    target = _words(answer)
    best, best_score = 0, -1
    for i in range(len(rows)):
        score = len(_words(" ".join(rows[i:i + lines])) & target)
        if score > best_score:
            best, best_score = i, score
    text = "\n".join(rows[best:best + lines])
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + " …"


@lru_cache(maxsize=1)
def catalog_paths() -> dict[str, str]:
    """doc file name -> sorted path (relative to SORTED_DIR), canonical rows only."""
    if not config.CATALOG_PATH.exists():
        return {}
    with open(config.CATALOG_PATH, newline="") as f:
        return {r["file_name"]: r["sorted_path"] for r in csv.DictReader(f)
                if r["is_canonical"] == "True" and r["sorted_path"]}


def doc_path(doc_file: str = "", sorted_path: str = "") -> Path | None:
    rel = sorted_path or catalog_paths().get(doc_file, "")
    path = config.SORTED_DIR / rel if rel else None
    return path if path and path.is_file() else None


def doc_markdown(path: Path) -> str:
    """Full doc for 'Open doc': YAML header dropped, garbled layers repaired like at ingest."""
    from gbi_rag.discovery.extract import parse_front_matter

    _, text = parse_front_matter(path.read_text())
    return textfix.clean(text)


def _leading_number(doc_file: str) -> str:
    m = re.match(r"(\d+(?:\.\d+[A-Z]?)*)", doc_file)
    return m.group(1) if m else ""


def project_examples(chunk: dict, question: str | None = None) -> dict:
    """Wake Tech docs the manual links to for a manual chunk's credit group.

    When a question number is given, docs whose file name starts with a related number (same
    question, a sub-question, or its parent) come first; the others follow.

    Returns:
        {"available": [(doc_file, Path)], "missing": [file names not converted or not found]}
    """
    linked = [x for x in chunk.get("linked_docs", "").split("; ") if x]
    missing = [x for x in chunk.get("linked_missing", "").split("; ") if x]
    q = question or chunk.get("question", "")

    def related(doc_file: str) -> bool:
        n = _leading_number(doc_file)
        return bool(q and n and (n == q or n.startswith(q + ".") or q.startswith(n + ".")))

    available = []
    for doc_file in sorted(linked, key=lambda d: not related(d)):
        path = doc_path(doc_file)
        if path:
            available.append((doc_file, path))
        else:
            missing.append(doc_file)
    return {"available": available, "missing": missing}
