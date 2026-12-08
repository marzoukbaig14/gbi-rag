# ADR 0003: Document discovery pipeline

Status: Accepted

## Context

- GBI sent a pile of zipped support documents, some nested inside other zips. Before building the real index we need to know what we have, what is useful, and what is missing.
- GBI's data guide for the pipeline engineer (kept in `data/reference/`, NDA) says how the documents are organized:
  - Every `.md` document starts with a YAML header: `title`, `green_globes_criterion`, `assessment_area`, `document_category`, `document_type`, `document_date`, `author_organization`, `source_files`, `extraction`, `notes`.
  - That metadata is authoritative. It should stay attached to every chunk and be used for filtering and citations.
  - When documents disagree, prefer the newest `document_date` but keep the older one: both are correct for their date.
  - `extraction` and `notes` carry caveats (for example "transcribed from an image") that should lower confidence.
- The documents are under NDA (ADR 0001) and must not reach hosted APIs (ADR 0002).
- On the team's Macs, `~/Desktop` and `~/Documents` are synced to OneDrive. NDA files must never land there.

## Decision

- **A separate module**, `src/gbi_rag/discovery/`, run with `uv run python -m gbi_rag.discovery`. It runs before ingest and does not change the ingest or index code.
- **Inputs and outputs stay in the repo under `data/` (gitignored):**
  - `data/incoming/`: the zips, read only.
  - `data/extracted/`: unzipped originals, never edited.
  - `data/sorted/`: renamed copies.
  - `data/catalog.csv`, `data/reports/`, `data/cache/`, `data/logs/`.
  - `data/corrections.csv`: human fixes to the tags.
- **A path guard runs first.** It resolves the real path (following symlinks) of the repo and of every input and output folder. It aborts if any contains `OneDrive` or `CloudStorage`, or if a folder resolves outside the repo.
- **Extraction:**
  - pypdf for PDF, python-docx for docx, openpyxl for xlsx, the standard library for HTML, txt, md and csv.
  - Unsupported types are logged, not fatal.
  - Zip members with absolute paths or `..` are refused.
- **GBI's YAML metadata wins.** When a document has a header, its fields go into the catalog as they are, and they override the LLM's guess for program, version, criterion and assessment area. The LLM fills the gaps (documents without headers) and adds what the header doesn't give: doc type, relevance and summary.
- **Tags come from local Qwen through Ollama** at `http://localhost:11434`, the same model as ADR 0002.
  - The prompt sends the title plus a capped text sample (the start and the middle).
  - Ollama's JSON-schema output mode is used. The reply is validated in Python, with one retry, and failures are marked.
  - Results are cached by sha256, model and prompt version, so reruns skip files that are already tagged.
- **"project evidence" is added to the doc_type list.** Per the data guide, most documents are Wake Tech evidence that a credit is met: compliance logs, EPDs, tracking logs and meeting decks. None of the planned values fit them, and "other" would hide most of the corpus.
- **Duplicates:**
  - Exact duplicates are files with the same sha256.
  - Near-duplicates or versions are documents whose text overlaps heavily (word 5-gram Jaccard or containment).
  - In each group the newest copy (by `document_date`, then by the larger bundle it came in) is kept, and the others go to `data/sorted/_archive/`.
  - Documents with the same title but different dates and different text (for example a monthly update deck) are a **series**, not duplicates. They are flagged but not archived, because the guide says each one is correct for its date.
- **Sorted copies:**
  - Copies go to `data/sorted/<program>/<doc_type>/`.
  - Names are lowercase and hyphenated, in the form `<program>-<version>-<criterion>-<title>.<ext>`.
  - The criterion code keeps its dots (`6.2.1.3.1`), so files sort by credit number like GBI's own names and the code stays searchable.
- **Human corrections** go in `data/corrections.csv` (sha256, field, value, reason). The pipeline applies them on every run and shows them in the catalog's `corrected` column, so a rerun never loses a fix.

## Consequences

- Discovery is fully local and repeatable. A rerun only calls Qwen for new or changed files.
- The catalog, the sorted copies and the reports contain NDA-derived text (titles and summaries). They live under `data/` and are never committed.
- Adds three dependencies: `pyyaml`, `python-docx` and `openpyxl`.
- The current ingest reads only PDFs and splits text into fixed-size character chunks. The GBI corpus is Markdown with YAML headers, `##` and `###` headings, `<!-- page N -->` markers and tables. Ingest will need its own ADR to parse headers, split on headings and page markers, keep tables whole, and copy the metadata onto every chunk (see `data/reports/discovery-report.md`).
