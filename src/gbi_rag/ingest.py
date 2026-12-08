"""Load the corpus and split it into chunks with citation metadata.

Two chunkers share one corpus (ADR 0004):
- chunk_v1: structure-aware. One chunk per ### question in criteria docs, ## sections and
  page markers in evidence docs, tables never split, header metadata on every chunk.
- chunk_naive: the v0 baseline. Fixed 800-character windows over the raw file text.

load_pdf / chunk_pages are the v0 PDF path, kept for reference and tests.
"""

import csv
import re
from pathlib import Path

from pypdf import PdfReader

from gbi_rag import config, textfix
from gbi_rag.discovery.extract import parse_front_matter


def load_pdf(path: str | Path) -> list[dict]:
    """Extract text from a PDF, one dict per non-empty page.

    Args:
        path: Path to the PDF file.

    Returns:
        A list of dicts, one per page that has text, each with keys:
            source (str): the PDF file name.
            page (int): 1-based page number.
            text (str): extracted page text, stripped.
    """
    path = Path(path)
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"source": path.name, "page": i, "text": text})
    return pages


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into fixed-size character chunks that overlap.

    Each chunk starts ``size - overlap`` characters after the previous one, so
    consecutive chunks share ``overlap`` characters. The last chunk may be shorter.

    Args:
        text: The text to split.
        size: Maximum characters per chunk. Must be positive.
        overlap: Characters shared between consecutive chunks. Must be >= 0 and < size.

    Returns:
        A list of chunk strings (empty if text is empty).

    Raises:
        ValueError: if size <= 0, overlap < 0, or overlap >= size.
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if overlap < 0 or overlap >= size:
        raise ValueError(f"overlap must be >= 0 and < size ({size}), got {overlap}")
    if not text:
        return []
    step = size - overlap
    chunks = []
    start = 0
    while True:
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += step
    return chunks


def chunk_pages(
    pages: list[dict],
    size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Chunk each page's text while keeping its source and page metadata.

    Chunks never span pages, so every chunk maps to exactly one page citation.

    Args:
        pages: Output of load_pdf (dicts with source, page, text).
        size: Characters per chunk.
        overlap: Characters shared between consecutive chunks.

    Returns:
        A flat list of dicts, one per chunk, each with keys:
            id (str): f"{source}-p{page}-c{n}", n counting from 0 within the page.
            text (str): chunk text.
            source (str): the PDF file name.
            page (int): 1-based page number.
    """
    chunks = []
    for p in pages:
        for n, text in enumerate(chunk_text(p["text"], size, overlap)):
            chunks.append(
                {
                    "id": f"{p['source']}-p{p['page']}-c{n}",
                    "text": text,
                    "source": p["source"],
                    "page": p["page"],
                }
            )
    return chunks


def load_all(raw_dir: str | Path = config.RAW_DIR) -> list[dict]:
    """Load every PDF in raw_dir (sorted by name) into one flat list of pages."""
    pages = []
    for pdf in sorted(Path(raw_dir).glob("*.pdf")):
        pages.extend(load_pdf(pdf))
    return pages



# --- v1 corpus (ADR 0004) ---

# The business continuity plan is 20% of all text but supports one credit.
EXCLUDED_CRITERIA = {"1.1.3.2"}
# bge-small embeds at most 512 tokens (~2000 characters); tables may exceed this.
MAX_CHUNK_CHARS = 2000
COLLECTIONS = {"Criteria-Manual": "nc2021-criteria"}
EVIDENCE_COLLECTION = "wake-tech-evidence"
HEADER_FIELDS = [
    "title", "green_globes_criterion", "assessment_area", "section", "document_category", "document_type",
    "document_date", "author_organization", "source_pages", "extraction", "notes", "points_available",
]
PAGE_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)
# Question ids can carry path letters: 2.2.1.5, 1.3.1A.1, 1.3.1B.1A.
QUESTION_HEADING_RE = re.compile(r"^###\s+(\d[\w.]*\w)")
QUESTION_LIST_RE = re.compile(r"^- \*\*(\d[\w.]*\w):\*\*\s*(.+)$", re.MULTILINE)
CAVEAT_NOTES_RE = re.compile(r"validity|expir|conflict", re.IGNORECASE)
CONFLICT_SENTENCE_RE = re.compile(
    r"(?:^|\n)\s*\**Note:?\**:?\s*([^\n]*?\b(?:while the|whereas|conflicts?|disagrees?)\b[^\n]*)", re.IGNORECASE
)


def load_corpus(catalog: Path = config.CATALOG_PATH, sorted_dir: Path = config.SORTED_DIR,
                clean_text: bool = True) -> list[dict]:
    """Canonical NC docs from the discovery catalog, with their YAML header parsed.

    Keeps catalog rows that are canonical, sorted under nc/, Markdown, not READMEs or
    manifests (doc_type "other"), and not an excluded criterion.

    Returns:
        A list of dicts with keys doc_file (original file name), path, sorted_path (relative to
        sorted_dir), header (dict), body (text after the header, repaired by textfix unless
        clean_text is False), raw (whole file text, never repaired: naive uses it). Sorted by doc_file.
    """
    if not catalog.exists():
        raise FileNotFoundError(f"{catalog} not found. Run discovery first: uv run python -m gbi_rag.discovery")
    docs = []
    with open(catalog, newline="") as f:
        for row in csv.DictReader(f):
            if (row["is_canonical"] != "True" or not row["sorted_path"].startswith("nc/") or row["ext"] != ".md"
                    or row["doc_type"] == "other" or row["criterion"] in EXCLUDED_CRITERIA):
                continue
            path = sorted_dir / row["sorted_path"]
            raw = path.read_text()
            header, body = parse_front_matter(raw)
            if clean_text:
                body = textfix.clean(body)
            docs.append({"doc_file": row["file_name"], "path": path, "sorted_path": row["sorted_path"],
                         "header": header, "body": body, "raw": raw})
    return sorted(docs, key=lambda d: d["doc_file"])


def doc_caveat(header: dict) -> str:
    """Doc-level caveat from the header: transcribed text, or notes about validity or conflicts."""
    out = []
    if "transcri" in str(header.get("extraction", "")).lower():
        out.append("Values were transcribed from an image in the source PDF; verify them against the source.")
    notes = str(header.get("notes") or "")
    if CAVEAT_NOTES_RE.search(notes):
        out.append(notes)
    return " ".join(out)


def chunk_caveat(header: dict, text: str) -> str:
    """Doc-level caveat plus any conflict the chunk's own text notes."""
    parts = [doc_caveat(header)]
    for m in CONFLICT_SENTENCE_RE.finditer(text):
        parts.append(f"The source notes a conflict: {m.group(1).strip()}")
    return " ".join(p for p in parts if p)


LINKED_DOC_RE = re.compile(r"^- `([^`]+\.md)`", re.MULTILINE)


def linked_project_docs(body: str) -> tuple[list[str], list[str]]:
    """Wake Tech docs the manual's "Wake Tech project examples" section links to.

    Returns:
        (converted doc file names, names of linked files not converted yet)
    """
    m = re.search(r"(?ms)^## Wake Tech project examples\n(.*?)(?=^## |\Z)", body)
    if not m:
        return [], []
    section = m.group(1)
    converted = LINKED_DOC_RE.findall(section)
    missing_part = section.split("not converted yet:", 1)[1] if "not converted yet:" in section else ""
    missing = [line[2:].strip() for line in missing_part.splitlines() if line.startswith("- ")]
    return converted, missing


def doc_metadata(doc: dict) -> dict:
    """Header fields copied onto every chunk. Chroma metadata must be str/int/float/bool."""
    h = doc["header"]
    sources = h.get("source_files") or []
    if isinstance(sources, str):
        sources = [sources]
    meta = {field: str(h.get(field) or "") for field in HEADER_FIELDS}
    meta.update(
        criterion=meta.pop("green_globes_criterion"),
        source_files="; ".join(sources),
        source_file=sources[0] if sources else doc["doc_file"],
        collection=COLLECTIONS.get(h.get("document_category", ""), EVIDENCE_COLLECTION),
        program="NC",
        program_version="2021",
        doc_file=doc["doc_file"],
        sorted_path=doc.get("sorted_path", ""),
    )
    if meta["collection"] == "nc2021-criteria":
        converted, missing = linked_project_docs(doc["body"])
        meta.update(linked_docs="; ".join(converted), linked_missing="; ".join(missing))
    return meta


def _blocks(text: str) -> list[str]:
    """Split text into blocks at blank lines; consecutive table rows (| a | b |) form one block."""
    blocks, current, in_table = [], [], False
    for line in text.splitlines():
        is_table = line.strip().startswith("|")
        if not line.strip() or (current and is_table != in_table):
            if current:
                blocks.append("\n".join(current))
            current = [line] if line.strip() else []
        else:
            current.append(line)
        in_table = is_table if line.strip() else False
    if current:
        blocks.append("\n".join(current))
    return [b for b in blocks if b.strip()]


def _split_long(block: str, limit: int) -> list[str]:
    """A table stays whole. A long non-table block is cut at line breaks, then at spaces."""
    if len(block) <= limit or block.lstrip().startswith("|"):
        return [block]
    pieces, current = [], ""
    for line in block.splitlines():
        while len(line) > limit:
            cut = line.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:cut])
            line = line[cut:].lstrip()
        if current and len(current) + len(line) + 1 > limit:
            pieces.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        pieces.append(current)
    return pieces


def pack(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Group blocks into pieces of at most limit characters without ever splitting a table."""
    pieces, current = [], ""
    for block in _blocks(text):
        for part in _split_long(block, limit):
            if current and len(current) + len(part) + 2 > limit:
                pieces.append(current)
                current = part
            else:
                current = f"{current}\n\n{part}" if current else part
    if current:
        pieces.append(current)
    return pieces


def _sections(body: str, level: int) -> list[tuple[str, str]]:
    """Split on headings of exactly this level: [(heading text, section text incl. heading)]."""
    marker = "#" * level + " "
    parts = re.split(rf"(?m)^(?={re.escape(marker)})", body)
    out = []
    for part in parts:
        if not part.strip():
            continue
        first = part.splitlines()[0]
        heading = first[len(marker):].strip() if first.startswith(marker) else ""
        out.append((heading, part))
    return out


def _page_split(text: str, start_page: int | None) -> list[tuple[int | None, str]]:
    """Split at <!-- page N --> markers: [(page the piece is on, text without the marker)]."""
    out, page, last = [], start_page, 0
    for m in PAGE_RE.finditer(text):
        if text[last:m.start()].strip():
            out.append((page, text[last:m.start()]))
        page, last = int(m.group(1)), m.end()
    if text[last:].strip():
        out.append((page, text[last:]))
    return out


def _question_points(text: str) -> str:
    """Max points for a question, from 'max N' or '(N points)' in its scoring text."""
    maxes = [int(n) for n in re.findall(r"\bmax\.?\s*(\d+)", text, re.IGNORECASE)]
    if maxes:
        return str(max(maxes))
    pts = [int(n) for n in re.findall(r"\((\d+)\s+points?\)", text, re.IGNORECASE)]
    return str(max(pts)) if pts else ""


def chunk_v1(doc: dict, limit: int = MAX_CHUNK_CHARS) -> list[dict]:
    """Structure-aware chunks for one corpus doc (see module docstring and ADR 0004).

    Returns:
        Dicts with id, text (prefix + content), page (int or ""), section, question,
        question_text, question_points, caveat, and every doc_metadata field.
    """
    meta = doc_metadata(doc)
    body = doc["body"]
    questions = dict(QUESTION_LIST_RE.findall(body))
    pieces: list[tuple[str, str, int | None, str]] = []  # (section, text, page, question)

    first_q = re.search(r"(?m)^### ", body)
    if meta["collection"] == "nc2021-criteria" and first_q:
        for heading, text in _sections(body[: first_q.start()], 2):
            pieces += [(heading or meta["title"], t, None, "") for t in pack(text, limit)]
        for heading, text in _sections(body[first_q.start():], 3):
            m = QUESTION_HEADING_RE.match("### " + heading)
            q = m.group(1) if m else ""
            subs = _sections(text, 4) if len(text) > limit else [(heading, text)]
            for _, sub in subs:
                pieces += [(heading, t, None, q) for t in pack(sub, limit)]
    else:
        page = None
        for heading, text in _sections(body, 2):
            for pg, part in _page_split(text, page):
                page = pg
                pieces += [(heading or meta["title"], t, pg, "") for t in pack(part, limit)]

    # A heading followed directly by a page marker leaves a heading-only piece; the heading is
    # already in the prefix of the next chunk, so drop it rather than index an empty chunk.
    pieces = [p for p in pieces if any(line.strip() and not line.lstrip().startswith("#")
                                       for line in p[1].splitlines())]
    chunks = []
    for n, (section, text, page, q) in enumerate(pieces):
        where = f"Criterion {meta['criterion']} ({meta['assessment_area']})" if meta["criterion"] != "general" \
            else meta["assessment_area"]
        prefix = f"{meta['title']} | {where} | {section}"
        if q and meta.get("points_available"):
            # the group total lives in the group's intro; copy it so "how many points is X worth" finds it
            prefix += f" | credit group {meta['criterion']} total: {meta['points_available']} points"
        prefix += "\n\n"
        chunks.append({
            **meta,
            "id": f"{doc['doc_file']}#c{n}",
            "text": prefix + text.strip(),
            "page": page if page is not None else "",
            "section": section,
            "question": q,
            "question_text": questions.get(q, ""),
            "question_points": _question_points(text) if q else "",
            "caveat": chunk_caveat(doc["header"], text),
        })
    return chunks


def chunk_naive(doc: dict, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    """The v0 baseline on this corpus: fixed windows over the raw file text, minimal metadata.

    Only the source file and the last page marker before each window are kept, as v0 kept
    file and page. doc_file is stored for scoring the eval, never used for retrieval.
    """
    raw = doc["raw"]
    header = doc["header"]
    sources = header.get("source_files") or [doc["doc_file"]]
    source = sources[0] if isinstance(sources, list) else str(sources)
    markers = [(m.start(), int(m.group(1))) for m in PAGE_RE.finditer(raw)]
    chunks, step = [], size - overlap
    for n, text in enumerate(chunk_text(raw, size, overlap)):
        start = n * step
        page = next((p for pos, p in reversed(markers) if pos <= start), "")
        chunks.append({"id": f"{doc['doc_file']}#n{n}", "text": text, "source_file": source, "page": page,
                       "doc_file": doc["doc_file"], "caveat": ""})
    return chunks


def build_chunks(pipeline: str = config.PIPELINE, docs: list[dict] | None = None) -> list[dict]:
    """All chunks of the corpus for one pipeline config."""
    docs = load_corpus() if docs is None else docs
    chunker = {"v1": chunk_v1, "naive": chunk_naive}[pipeline]
    return [c for d in docs for c in chunker(d)]


if __name__ == "__main__":
    import statistics
    import sys

    pipeline = sys.argv[1] if len(sys.argv) > 1 else config.PIPELINE
    docs = load_corpus()
    chunks = build_chunks(pipeline, docs)
    sizes = [len(c["text"]) for c in chunks]
    by_collection = {}
    for c in chunks:
        by_collection[c.get("collection", "-")] = by_collection.get(c.get("collection", "-"), 0) + 1
    print(f"Pipeline: {pipeline}")
    print(f"Docs:     {len(docs)}")
    print(f"Chunks:   {len(chunks)} {by_collection}")
    print(f"Chars:    median {statistics.median(sizes):.0f}, max {max(sizes)}")
    print(f"Caveats:  {sum(bool(c['caveat']) for c in chunks)} chunks")
    sample = chunks[len(chunks) // 2]
    print(f"\nSample chunk {sample['id']}:\n{sample['text'][:1200]}")
