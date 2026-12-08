"""Extract text and metadata from one file, and judge extraction quality.

Supported: PDF (pypdf), docx (python-docx), xlsx (openpyxl), html, txt, md, csv.
Anything else is reported as unsupported instead of raising.
"""

import csv
import io
import re
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path

import yaml

SUPPORTED = {".pdf", ".docx", ".xlsx", ".html", ".htm", ".txt", ".md", ".csv"}

# A PDF page with fewer extractable characters than this is probably a scanned image.
SCANNED_CHARS_PER_PAGE = 100
# Share of non-empty lines that are table rows above which a doc counts as table heavy.
TABLE_HEAVY_SHARE = 0.5

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
PAGE_MARKER_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)
HEADING_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
ISO_DATE_RE = re.compile(r"\b(20\d\d|19\d\d)-(0[1-9]|1[0-2])(?:-([0-2]\d|3[01]))?\b")
LONG_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),\s+(20\d\d|19\d\d)\b"
)
DOC_VERSION_RE = re.compile(r"\bversion\s+(\d+(?:\.\d+)+)\b", re.IGNORECASE)
PROGRAM_VERSION_RE = re.compile(r"\(v(20\d\d)\)|\b(?:NC|EB|New Construction|Existing Buildings)\s+(20\d\d)\b")
PROGRAM_PATTERNS = [
    ("NC", re.compile(r"\bNew Construction\b|\bGreen Globes NC\b|\bNC[ -]?20\d\d\b")),
    ("Existing Buildings", re.compile(r"\bExisting Buildings?\b|\bGreen Globes EB\b")),
    ("Multifamily", re.compile(r"\bMulti-?family\b", re.IGNORECASE)),
    ("Interiors", re.compile(r"\bSustainable Interiors\b|\bGreen Globes SI\b")),
]


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Split a YAML header (between --- lines at the top) from the body.

    Returns:
        (header dict, body). The header is {} if there is none or it isn't valid YAML.
    """
    m = FRONT_MATTER_RE.match(text)
    if not m:
        return {}, text
    try:
        header = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        return {}, text
    if not isinstance(header, dict):
        return {}, text
    # YAML turns 2023-06-08 into a date object; keep everything as plain strings.
    clean = {}
    for k, v in header.items():
        if isinstance(v, (date, datetime)):
            v = v.isoformat()
        elif isinstance(v, list):
            v = [str(x) for x in v]
        elif v is not None:
            v = str(v)
        clean[str(k)] = v
    return clean, text[m.end() :]


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.title, self._skip, self._in_title = [], "", 0, False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "table"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _pdf(path: Path) -> dict:
    from pypdf import PdfReader

    reader = PdfReader(path)
    if reader.is_encrypted:
        reader.decrypt("")
    pages = [(p.extract_text() or "") for p in reader.pages]
    meta = reader.metadata or {}
    created = str(meta.get("/CreationDate") or "")
    m = re.match(r"D:(\d{4})(\d{2})(\d{2})", created)
    return {
        "pages_text": pages,
        "page_count": len(pages),
        "meta_title": str(meta.get("/Title") or "").strip(),
        "meta_date": f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else "",
    }


def _docx(path: Path) -> dict:
    import docx

    d = docx.Document(str(path))
    lines = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            lines.append("| " + " | ".join(c.text.strip() for c in row.cells) + " |")
    props = d.core_properties
    when = props.modified or props.created
    return {
        "text": "\n".join(lines),
        "meta_title": (props.title or "").strip(),
        "meta_date": when.date().isoformat() if when else "",
        "meta_version": (props.version or "").strip(),
    }


def _xlsx(path: Path) -> dict:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    lines = []
    for ws in wb.worksheets:
        lines.append(f"## Sheet: {ws.title}")
        for row in ws.iter_rows(values_only=True):
            cells = ["" if v is None else str(v) for v in row]
            if any(cells):
                lines.append("| " + " | ".join(cells) + " |")
    props = wb.properties
    wb.close()
    when = props.modified or props.created
    return {
        "text": "\n".join(lines),
        "meta_title": (props.title or "").strip(),
        "meta_date": when.date().isoformat() if when else "",
    }


def _html(path: Path) -> dict:
    parser = _HTMLText()
    parser.feed(_read_text(path))
    text = re.sub(r"\n\s*\n+", "\n\n", "".join(parser.parts))
    return {"text": text.strip(), "meta_title": parser.title.strip()}


def _csv(path: Path) -> dict:
    text = _read_text(path)
    rows = list(csv.reader(io.StringIO(text)))
    return {"text": "\n".join("| " + " | ".join(r) + " |" for r in rows if any(r))}


def first_date(text: str) -> str:
    """First ISO (2023-06-08 or 2023-06) or long-form (June 6, 2023) date in text, as ISO."""
    candidates = []
    if m := ISO_DATE_RE.search(text):
        candidates.append((m.start(), m.group(0)))
    if m := LONG_DATE_RE.search(text):
        month = datetime.strptime(m.group(1), "%B").month
        candidates.append((m.start(), f"{m.group(3)}-{month:02d}-{int(m.group(2)):02d}"))
    return min(candidates)[1] if candidates else ""


def detect_program(text: str) -> str:
    """Green Globes program named in the text (first match in PROGRAM_PATTERNS order), or ''."""
    for name, pattern in PROGRAM_PATTERNS:
        if pattern.search(text):
            return name
    return ""


def table_share(text: str) -> float:
    """Share of non-empty lines that look like table rows (| a | b |)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    return sum(ln.startswith("|") and ln.endswith("|") for ln in lines) / len(lines)


def classify_quality(text: str, page_count: int | None, suffix: str) -> str:
    """'empty', 'scanned' (PDF with very few chars per page), 'table_heavy', or 'good'."""
    if not text.strip():
        return "scanned" if suffix == ".pdf" and page_count else "empty"
    if suffix == ".pdf" and page_count and len(text.strip()) / page_count < SCANNED_CHARS_PER_PAGE:
        return "scanned"
    if suffix in (".xlsx", ".csv") or table_share(text) >= TABLE_HEAVY_SHARE:
        return "table_heavy"
    return "good"


def extract(path: Path) -> dict:
    """Extract one file's text and metadata.

    Returns:
        A dict with keys:
            supported (bool), error (str), text (str, header removed), pages_text
            (list[str] | None, per-page text when the format has pages), page_count
            (int | None), front_matter (dict), title, date, date_source ('header',
            'metadata', 'text' or ''), program, program_version,
            doc_version, criterion (str, '' when unknown), quality (str),
            table_share (float).
    """
    suffix = path.suffix.lower()
    out = {
        "supported": suffix in SUPPORTED,
        "error": "",
        "text": "",
        "pages_text": None,
        "page_count": None,
        "front_matter": {},
    }
    if not out["supported"]:
        out["error"] = f"unsupported type {suffix or '(none)'}"
        out.update(quality="unsupported", table_share=0.0, title=path.stem, date="", date_source="", program="",
                   program_version="", doc_version="", criterion="")
        return out

    raw: dict = {}
    try:
        if suffix == ".pdf":
            raw = _pdf(path)
            raw["text"] = "\n\n".join(raw["pages_text"])
        elif suffix == ".docx":
            raw = _docx(path)
        elif suffix == ".xlsx":
            raw = _xlsx(path)
        elif suffix in (".html", ".htm"):
            raw = _html(path)
        elif suffix == ".csv":
            raw = _csv(path)
        else:
            raw = {"text": _read_text(path)}
    except Exception as e:  # a broken file must not stop the inventory
        out["error"] = f"{type(e).__name__}: {e}"
        raw = {"text": ""}

    text = raw.get("text", "")
    fm = {}
    if suffix == ".md":
        fm, text = parse_front_matter(text)
        markers = [int(n) for n in PAGE_MARKER_RE.findall(text)]
        if markers:
            # Split into marker-delimited pages so tagging can sample a middle page.
            parts = PAGE_MARKER_RE.split(text)
            out["pages_text"] = [parts[i + 1] for i in range(1, len(parts) - 1, 2)]
            out["page_count"] = max(markers)
    else:
        out["pages_text"] = raw.get("pages_text")
        out["page_count"] = raw.get("page_count")
    out["text"] = text
    out["front_matter"] = fm

    heading = HEADING_RE.search(text)
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    out["title"] = (
        fm.get("title")
        or raw.get("meta_title")
        or (heading.group(1).strip() if heading else "")
        or (first_line[:120] if suffix in (".txt", ".pdf", ".docx") else "")
        or path.stem
    )
    head = f"{out['title']}\n{fm.get('rating_system', '')}\n{text[:3000]}"
    if fm.get("document_date"):
        out["date"], out["date_source"] = fm["document_date"], "header"
    elif raw.get("meta_date"):
        out["date"], out["date_source"] = raw["meta_date"], "metadata"
    else:
        out["date"] = first_date(head)
        out["date_source"] = "text" if out["date"] else ""
    out["program"] = detect_program(f"{fm.get('rating_system', '')}\n{head}")
    pv = PROGRAM_VERSION_RE.search(f"{fm.get('rating_system', '')}\n{head}")
    out["program_version"] = next((g for g in pv.groups() if g), "") if pv else ""
    dv = DOC_VERSION_RE.search(f"{fm.get('notes', '')}\n{head}")
    out["doc_version"] = dv.group(1) if dv else raw.get("meta_version", "")
    out["criterion"] = fm.get("green_globes_criterion", "") or ""
    out["table_share"] = round(table_share(text), 2)
    out["quality"] = classify_quality(text, out["page_count"], suffix)
    return out
