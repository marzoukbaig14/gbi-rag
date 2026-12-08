"""Run discovery end to end and write data/catalog.csv, data/sorted/, and a stats report.

Usage:
    uv run python -m gbi_rag.discovery                 # full run (tags new files with Qwen)
    uv run python -m gbi_rag.discovery --skip-tagging  # reuse cached tags only, no LLM calls
"""

import argparse
import csv
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

from gbi_rag import config
from gbi_rag.discovery import dedup, organize, tag, unpack
from gbi_rag.discovery.extract import detect_program, extract
from gbi_rag.discovery.guard import UnsafePathError, check_paths

log = logging.getLogger("gbi_rag.discovery")

DATA = config.ROOT / "data"
DIRS = {
    "data": DATA,
    "incoming": DATA / "incoming",
    "extracted": DATA / "extracted",
    "sorted": DATA / "sorted",
    "reports": DATA / "reports",
    "cache": DATA / "cache",
    "logs": DATA / "logs",
}
CATALOG = DATA / "catalog.csv"
CORRECTIONS = DATA / "corrections.csv"
TAG_CACHE = DIRS["cache"] / "tags.json"
STATS = DIRS["reports"] / "discovery-stats.md"

# GBI's assessment_area header values -> our tag names.
FM_AREAS = {
    "project management": "project management",
    "site": "site",
    "energy": "energy",
    "water efficiency": "water",
    "water": "water",
    "materials": "materials",
    "indoor environment": "indoor environment",
    "emissions": "emissions",
}
FM_FIELDS = ["assessment_area", "document_category", "document_type", "author_organization",
             "source_files", "extraction", "notes", "points_available", "source_pages"]
CORRECTABLE = ["program", "doc_type", "assessment_areas", "relevance", "summary"]

COLUMNS = [
    "path", "file_name", "ext", "size_bytes", "sha256", "bundle", "page_count", "char_count",
    "supported", "extract_error", "quality", "needs_ocr", "transcribed", "table_share",
    "title", "date", "date_source", "program_detected", "program_version", "doc_version", "criterion",
    *[f"fm_{f}" for f in FM_FIELDS],
    "dup_kind", "dup_group", "is_canonical", "duplicate_of", "similarity", "series_group",
    "qwen_program", "qwen_doc_type", "qwen_assessment_areas", "qwen_relevance", "qwen_summary",
    "tag_status", "tag_error", "corrected",
    "program", "doc_type", "assessment_areas", "relevance", "summary", "tag_source",
    "sorted_path",
]


def _setup_logging() -> None:
    DIRS["logs"].mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = logging.FileHandler(DIRS["logs"] / "discovery.log", mode="w")
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root = logging.getLogger("gbi_rag")
    root.handlers[:] = [file_handler, console]
    root.setLevel(logging.INFO)


def inventory(extracted: Path, files: dict[str, str]) -> tuple[list[dict], dict[str, dict]]:
    """One catalog row per extracted file, plus the full extraction keyed by path."""
    bundle_size = Counter(files.values())
    rows, texts = [], {}
    for rel in sorted(files):
        path = extracted / rel
        ex = extract(path)
        if not ex["supported"]:
            log.warning("unsupported file type, not extracted: %s", rel)
        elif ex["error"]:
            log.warning("extraction failed for %s: %s", rel, ex["error"])
        fm = ex["front_matter"]
        texts[rel] = ex
        rows.append({
            "path": rel,
            "file_name": path.name,
            "ext": path.suffix.lower() or "(none)",
            "size_bytes": path.stat().st_size,
            "sha256": unpack.sha256_file(path),
            "bundle": files[rel],
            "bundle_size": bundle_size[files[rel]],
            "page_count": ex["page_count"] if ex["page_count"] is not None else "",
            "char_count": len(ex["text"]),
            "supported": ex["supported"],
            "extract_error": ex["error"],
            "quality": ex["quality"],
            "needs_ocr": ex["quality"] == "scanned",
            "transcribed": "transcri" in str(fm.get("extraction", "")).lower(),
            "table_share": ex["table_share"],
            "title": ex["title"],
            "date": ex["date"],
            "date_source": ex["date_source"],
            "program_detected": ex["program"],
            "program_version": ex["program_version"],
            "doc_version": ex["doc_version"],
            "criterion": ex["criterion"],
            "fm_program": detect_program(str(fm.get("rating_system", ""))),
            **{f"fm_{f}": "; ".join(fm[f]) if isinstance(fm.get(f), list) else (fm.get(f) or "")
               for f in FM_FIELDS},
        })
    return rows, texts


def run_tagging(rows: list[dict], texts: dict[str, dict], skip: bool) -> None:
    """Fill qwen_* columns, calling Qwen once per distinct sha256 not already cached."""
    cache = tag.TagCache(TAG_CACHE)
    client = None
    todo = {}
    for r in rows:
        if r["sha256"] in todo or not texts[r["path"]]["text"].strip():
            continue
        if not cache.get(r["sha256"], config.LLM_MODEL):
            todo[r["sha256"]] = r
    if todo and not skip:
        client = tag.make_client()
        try:
            installed = {m.model for m in client.list().models}
        except ConnectionError as e:
            raise SystemExit(f"Can't reach Ollama at {tag.OLLAMA_HOST}. Start the Ollama app and rerun.") from e
        if config.LLM_MODEL not in installed:
            raise SystemExit(f"Ollama model {config.LLM_MODEL} is not installed. Run: ollama pull {config.LLM_MODEL}")
        print(f"Tagging {len(todo)} distinct documents with {config.LLM_MODEL} (cached: "
              f"{len({r['sha256'] for r in rows}) - len(todo)})")
        for i, (sha, r) in enumerate(sorted(todo.items(), key=lambda kv: kv[1]["path"]), start=1):
            ex = texts[r["path"]]
            entry = tag.tag_document(client, r["title"], r["file_name"], ex["text"], ex["pages_text"])
            cache.put(sha, entry)
            print(f"  [{i}/{len(todo)}] {entry['status']:6} {r['file_name']}", flush=True)
    for r in rows:
        if not texts[r["path"]]["text"].strip():
            r.update(tag_status="skipped (no text)", tag_error="")
            continue
        entry = cache.data.get(r["sha256"])
        if not entry or (entry["status"] == "ok" and not cache.get(r["sha256"], config.LLM_MODEL)):
            r.update(tag_status="not tagged", tag_error="")
            continue
        r["tag_status"], r["tag_error"] = entry["status"], entry["error"]
        t = entry["tags"] or {}
        r["qwen_program"] = t.get("program", "")
        r["qwen_doc_type"] = t.get("doc_type", "")
        r["qwen_assessment_areas"] = "; ".join(t.get("assessment_areas", []))
        r["qwen_relevance"] = t.get("relevance", "")
        r["qwen_summary"] = t.get("summary", "")


def load_corrections(path: Path) -> dict[str, dict[str, tuple[str, str]]]:
    """{sha256: {field: (value, reason)}} from data/corrections.csv, skipping invalid rows."""
    if not path.exists():
        return {}
    out = defaultdict(dict)
    with open(path, newline="") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            field, value = row.get("field", "").strip(), row.get("value", "").strip()
            ok = field in CORRECTABLE
            if field == "program":
                ok = value in tag.PROGRAMS
            elif field == "doc_type":
                ok = value in tag.DOC_TYPES
            elif field == "assessment_areas":
                ok = all(a.strip() in tag.AREAS for a in value.split(";") if a.strip())
            elif field == "relevance":
                ok = value in {"1", "2", "3", "4", "5"}
            if not ok:
                log.warning("corrections.csv line %d ignored: bad field/value %r=%r", n, field, value)
                continue
            out[row["sha256"].strip()][field] = (value, row.get("reason", "").strip())
    return out


def apply_effective(rows: list[dict], corrections: dict) -> None:
    """Final tags: human correction > GBI's YAML header > Qwen (see ADR 0003)."""
    for r in rows:
        sources, fixes = [], []
        fm_area = FM_AREAS.get(r["fm_assessment_area"].strip().lower(), "")
        fm_doc_type = "technical reference manual" if "technical reference manual" in r["fm_document_type"].lower() else ""
        candidates = {
            "program": [("header", r["fm_program"]), ("qwen", r.get("qwen_program", ""))],
            "doc_type": [("header", fm_doc_type), ("qwen", r.get("qwen_doc_type", ""))],
            "assessment_areas": [("header", fm_area), ("qwen", r.get("qwen_assessment_areas", ""))],
            "relevance": [("qwen", r.get("qwen_relevance", ""))],
            "summary": [("qwen", r.get("qwen_summary", ""))],
        }
        default = {"program": "unknown", "doc_type": "other", "assessment_areas": "", "relevance": "", "summary": ""}
        for field, options in candidates.items():
            src, value = next(((s, v) for s, v in options if v != ""), ("none", default[field]))
            if field in corrections.get(r["sha256"], {}):
                new, reason = corrections[r["sha256"]][field]
                fixes.append(f"{field}: {value or '(blank)'} -> {new}" + (f" ({reason})" if reason else ""))
                src, value = "corrected", new
            r[field] = value
            sources.append(f"{field}={src}")
        r["corrected"] = "; ".join(fixes)
        r["tag_source"] = "; ".join(sources)


def write_catalog(rows: list[dict]) -> None:
    with open(CATALOG, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def check_manifests(extracted: Path, rows: list[dict]) -> list[str]:
    """Compare each _manifest.csv's rag_file list with the .md files next to it."""
    notes = []
    for r in rows:
        if r["file_name"] != "_manifest.csv":
            continue
        folder = Path(r["path"]).parent
        with open(extracted / r["path"], newline="", encoding="utf-8-sig") as f:
            listed = {row["rag_file"] for row in csv.DictReader(f) if row.get("rag_file")}
        present = {x["file_name"] for x in rows if x["ext"] == ".md" and x["file_name"] != "README.md"
                   and Path(x["path"]).is_relative_to(folder)}
        missing, extra = sorted(listed - present), sorted(present - listed)
        notes.append(f"`{r['path']}`: lists {len(listed)}, found {len(present)}"
                     + (f"; missing: {', '.join(missing)}" if missing else "")
                     + (f"; not listed: {', '.join(extra)}" if extra else ""))
    return notes


def _table(header: list[str], body: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in body
    ]


def write_stats(rows: list[dict], manifest_notes: list[str]) -> None:
    """Machine-generated numbers behind the discovery report."""
    canon = [r for r in rows if r["is_canonical"]]
    usable = [r for r in canon if r["quality"] in ("good", "table_heavy")]
    pages = sum(int(r["page_count"]) for r in canon if str(r["page_count"]).isdigit())
    out = ["# Discovery stats", "", "Generated by `uv run python -m gbi_rag.discovery`. Numbers only; see discovery-report.md.", ""]
    out += [f"- Files extracted: {len(rows)} ({len({r['sha256'] for r in rows})} distinct by sha256)",
            f"- Canonical (after removing duplicates): {len(canon)}",
            f"- Usable text (canonical, good or table heavy): {len(usable)}",
            f"- Pages (canonical files with a page count): {pages}",
            f"- Characters of text (canonical): {sum(r['char_count'] for r in canon):,}", ""]
    out += ["## By file type", ""] + _table(["Type", "All files", "Canonical"], [
        [e, n, sum(r["ext"] == e for r in canon)] for e, n in Counter(r["ext"] for r in rows).most_common()])
    out += ["", "## Extraction quality (canonical)", ""] + _table(["Quality", "Files"], [
        [q, n] for q, n in Counter(r["quality"] for r in canon).most_common()])
    out += ["", f"Transcribed from images (per header): {sum(r['transcribed'] for r in canon)}", ""]
    combos = Counter((r["program"], r["doc_type"]) for r in canon)
    out += ["## Program x doc type (canonical)", ""] + _table(["Program", "Doc type", "Files"], [
        [p, d, n] for (p, d), n in sorted(combos.items())])
    area_rows = defaultdict(Counter)
    for r in canon:
        for a in (r["assessment_areas"].split("; ") if r["assessment_areas"] else ["(none)"]):
            area_rows[a][r["doc_type"]] += 1
    types = sorted({r["doc_type"] for r in canon})
    out += ["", "## Assessment area x doc type (canonical)", ""] + _table(
        ["Area", *types], [[a, *(area_rows[a][t] for t in types)] for a in sorted(area_rows)])
    out += ["", "## Relevance (canonical)", ""] + _table(["Relevance", "Files"], [
        [k or "(none)", n] for k, n in sorted(Counter(str(r["relevance"]) for r in canon).items())])
    out += ["", "## Bundles (zips) and overlap", ""]
    bundles = sorted({r["bundle"] for r in rows})
    shas = {b: {r["sha256"] for r in rows if r["bundle"] == b} for b in bundles}
    out += _table(["Bundle", "Files", *[f"shared with #{i + 1}" for i in range(len(bundles))]], [
        [f"#{i + 1} `{b}`", len(shas[b]), *(len(shas[b] & shas[o]) if o != b else "-" for o in bundles)]
        for i, b in enumerate(bundles)])
    out += ["", "## Duplicate groups", ""]
    groups = defaultdict(list)
    for r in rows:
        if r["dup_group"]:
            groups[r["dup_group"]].append(r)
    for gid in sorted(groups):
        keep = next(r for r in groups[gid] if r["is_canonical"])
        kinds = Counter(r["dup_kind"] for r in groups[gid] if not r["is_canonical"])
        out.append(f"- {gid}: keep `{keep['path']}`; archived {dict(kinds)}")
    series = defaultdict(list)
    for r in canon:
        if r["series_group"]:
            series[r["series_group"]].append(r)
    out += ["", "## Dated series (kept, not duplicates)", ""]
    for sid in sorted(series):
        out.append(f"- {sid}: " + "; ".join(f"{r['title']} ({r['date']})" for r in sorted(series[sid], key=lambda r: r["date"])))
    out += ["", "## Manifest check", ""] + [f"- {n}" for n in manifest_notes]
    problems = [r for r in rows if not r["supported"] or r["extract_error"] or r["quality"] in ("scanned", "empty")]
    out += ["", "## Extraction problems", ""] + ([f"- `{r['path']}`: {r['extract_error'] or r['quality']}" for r in problems] or ["- none"])
    failed = [r for r in rows if r.get("tag_status") == "failed"]
    untagged = sum(r.get("tag_status") == "not tagged" for r in rows)
    out += ["", "## Tagging problems", ""] + [f"- `{r['path']}`: failed: {r['tag_error']}" for r in failed]
    if untagged:
        out.append(f"- {untagged} files not tagged yet (run without --skip-tagging)")
    if not failed and not untagged:
        out.append("- none")
    STATS.write_text("\n".join(out) + "\n")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m gbi_rag.discovery", description=__doc__.splitlines()[0])
    parser.add_argument("--skip-tagging", action="store_true", help="use cached tags only; no Qwen calls")
    args = parser.parse_args(argv)
    try:
        check_paths(config.ROOT, DIRS)
    except UnsafePathError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    if not DIRS["incoming"].is_dir() or not any(DIRS["incoming"].iterdir()):
        print(f"Error: put the GBI zips in {DIRS['incoming']} first.", file=sys.stderr)
        return 1
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    _setup_logging()

    print("1/6 Unzipping")
    files = unpack.extract_all(DIRS["incoming"], DIRS["extracted"])
    print(f"    {len(files)} files in {DIRS['extracted']}")
    print("2/6 Inventory and text extraction")
    rows, texts = inventory(DIRS["extracted"], files)
    print("3/6 Duplicates")
    dups = dedup.find_duplicates([
        {"path": r["path"], "sha256": r["sha256"], "text": texts[r["path"]]["text"], "title": r["title"],
         "date": r["date"], "rank_date": r["date"] if r["date_source"] in ("header", "metadata") else "",
         "bundle_size": r["bundle_size"]} for r in rows])
    for r in rows:
        r.update(dups[r["path"]])
    print("4/6 Tagging")
    run_tagging(rows, texts, args.skip_tagging)
    apply_effective(rows, load_corrections(CORRECTIONS))
    print("5/6 Sorting copies")
    organize.organize(rows, DIRS["extracted"], DIRS["sorted"], DATA)
    print("6/6 Writing catalog and stats")
    write_catalog(rows)
    write_stats(rows, check_manifests(DIRS["extracted"], rows))
    canon = sum(r["is_canonical"] for r in rows)
    print(f"\nDone. {len(rows)} files, {canon} after removing duplicates.")
    print(f"  catalog: {CATALOG}\n  sorted:  {DIRS['sorted']}\n  stats:   {STATS}\n  log:     {DIRS['logs'] / 'discovery.log'}")
    return 0
