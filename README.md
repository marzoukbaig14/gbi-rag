# gbi-rag

A hand-rolled retrieval-augmented generation (RAG) assistant that answers questions about GBI's Green Globes certification questionnaire. Answers are grounded in GBI's NC 2021 Technical Reference Manual and the Wake Tech project evidence. They cite the source file and page or question, for example `[Green_Globes_..._Manual.pdf pp.A-B §6.2.1.1]`, and warn about expired, transcribed or conflicting sources. Everything runs locally: embeddings with sentence-transformers, vectors in Chroma, and the LLM (Qwen 2.5 7B) served by Ollama, so document text never leaves your machine. This is a standalone prototype and is not integrated with GBI's platform.

## Quickstart (Mac)

Prerequisites: [uv](https://docs.astral.sh/uv/) and the [Ollama app](https://ollama.com/download) installed and running.

```bash
gh repo clone marzoukbaig14/gbi-rag && cd gbi-rag
./scripts/setup.sh
# NDA docs, shared outside git; never commit them. Either copy a teammate's
# data/catalog.csv and data/sorted/, or put the GBI zips in data/incoming/ and run:
uv run python -m gbi_rag.discovery
uv run python -m gbi_rag.index              # builds both collections: gbi_v1 and gbi_naive
uv run streamlit run app/streamlit_app.py   # then open http://localhost:8501
```

**Windows, Linux, verify steps, settings, and troubleshooting: see [docs/setup.md](docs/setup.md).**

## Project layout

```
src/gbi_rag/config.py      settings with defaults, overridable in .env
src/gbi_rag/textfix.py     repair text garbled by overlapping PDF layers (code rules, no LLM)
src/gbi_rag/ingest.py      load the sorted corpus; structure-aware v1 chunks and naive 800-char chunks
src/gbi_rag/index.py       embed chunks locally and store in Chroma (one collection per config)
src/gbi_rag/retrieve.py    embedding search (optional BM25 hybrid), boosts, per-doc cap, path filter; criteria list for the UI
src/gbi_rag/present.py     source labels, snippets and linked project docs for the app
src/gbi_rag/questionnaire.py  the NC 2021 questionnaire parsed from the manual: options, paths, visibility, score estimate
src/gbi_rag/workspace.py   workspace projects (JSON in data/projects/), progress, CSV and Markdown export
src/gbi_rag/conversation.py   follow-up query rewriting and questions about the whole questionnaire
src/gbi_rag/evidence.py    evidence pre-check: read an upload in memory, compare it with a question, validate quotes
src/gbi_rag/demo.py        the Wake Tech demo project, built at runtime from data/reference/demo_prefill.json
src/gbi_rag/generate.py    grounded prompt, context budget, Ollama call (JSON or text), answer validation, ask(), CLI
src/gbi_rag/eval.py        run the GBI test questions, score, and report naive vs v1
src/gbi_rag/discovery/     unzip, inventory, dedupe, tag (local Qwen), and sort a new batch of GBI docs
app/streamlit_app.py       Streamlit app entry: Workspace (default) and Ask pages
app/workspace_page.py      mock NC 2021 questionnaire: project setup, answers, live score estimate, assistant panel
app/ask_page.py            free chat with optional question focus
app/ui.py                  shared pieces: compact source links, source dialog, assistant chat
app/evidence_ui.py         Attach evidence in the workspace question card
scripts/setup.sh           setup for Mac and Linux
scripts/setup.ps1          setup for Windows
scripts/run_smoke.py       ask every eval question and print answers and citations
eval/questions.jsonl       smoke-test questions (written for the v0 test PDF)
tests/                     pytest unit tests
docs/setup.md              full setup guide
docs/how-it-works.md       plain-English walkthrough of the pipeline
docs/adr/                  architecture decision records
.streamlit/config.toml     Streamlit settings (localhost only, headless, no usage stats)
data/raw/                  v0 test PDFs, no longer indexed (gitignored)
data/incoming/             zipped GBI doc batches for discovery (gitignored)
data/reference/            GBI briefs about the docs, and the optional glossary.txt (gitignored)
data/projects/             workspace projects saved by the app (gitignored, never indexed)
data/catalog.csv, data/sorted/   discovery output; the index reads these (gitignored)
data/eval/                 eval questions, runs, grades and results (gitignored, NDA)
chroma_db/                 vector index (gitignored)
```

## Document discovery

When a new batch of zipped GBI documents arrives, put the zips in `data/incoming/` and run:

```bash
uv run python -m gbi_rag.discovery
```

It unzips everything (including nested zips), inventories and extracts every file, finds duplicates, tags each document with the local Qwen model, and writes `data/catalog.csv`, renamed copies in `data/sorted/`, and `data/reports/discovery-stats.md`. Needs Ollama running. Details: [docs/setup.md](docs/setup.md#document-discovery).

## Pipelines and evaluation

Two configs run over the same corpus, embeddings and LLM ([ADR 0004](docs/adr/0004-v1-ingest-and-eval.md)):

- **`v1`** (default, v1.1 since [ADR 0005](docs/adr/0005-v1-1-polish.md)): garbled PDF headings repaired at ingest, one chunk per manual question or evidence section, header metadata on every chunk, embedding search with metadata boosts and a per-document cap (BM25 hybrid search is optional, `HYBRID=true`), JSON answers whose citations and caveats are checked in code.
- **`naive`**: the v0 baseline, 800-character windows and plain top-5.

`PIPELINE` in `.env` picks the one the app and CLI use. To measure them:

```bash
uv run python -m gbi_rag.eval --config naive
uv run python -m gbi_rag.eval --config v1.1      # also v1.1-nostruct, v1.1+hybrid, v1.1+hybrid-nostruct
uv run python -m gbi_rag.eval report             # after grading into data/eval/grades.csv
```

Results stay in `data/eval/` (NDA). Details: [docs/setup.md](docs/setup.md#evaluation).

## Learn more

- [docs/how-it-works.md](docs/how-it-works.md): how the pipeline works and why it's built this way
- [docs/adr/](docs/adr/): recorded decisions ([0001 RAG stack](docs/adr/0001-rag-stack.md), [0002 local LLM](docs/adr/0002-local-llm.md), [0003 discovery pipeline](docs/adr/0003-discovery-pipeline.md), [0004 v1 ingest and eval](docs/adr/0004-v1-ingest-and-eval.md), [0005 v1.1 polish](docs/adr/0005-v1-1-polish.md))
