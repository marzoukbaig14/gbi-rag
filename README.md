# gbi-rag

A hand-rolled retrieval-augmented generation (RAG) assistant that answers questions about GBI's Green Globes certification questionnaire. Answers are grounded in GBI's NC 2021 Technical Reference Manual and the Wake Tech project evidence. They cite the source file and page or question, for example `[Green_Globes_..._Manual.pdf pp.A-B §6.2.1.1]`, and warn about expired, transcribed or conflicting sources. Everything runs locally: embeddings with sentence-transformers, vectors in Chroma, and the LLM (Qwen 2.5 7B) served by Ollama, so document text never leaves your machine. This is a standalone prototype and is not integrated with GBI's platform.

## Quickstart (macOS, about 10 minutes plus downloads)

**1. Install uv and Ollama.** In Terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then download the Ollama app from https://ollama.com/download, drag it to Applications and open it (a llama icon appears in the menu bar). Open a new Terminal window so `uv` is on your PATH.

**2. Pull the model** (4.7 GB, once):

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
```

**3. Clone and install.** Clone outside `~/Desktop` and `~/Documents`: on many Macs those sync to OneDrive, and the NDA docs must not. The repo is private; if `git clone` asks for a password, run `gh auth login` and use `gh repo clone marzoukbaig14/gbi-rag` instead.

```bash
mkdir -p ~/code && cd ~/code
git clone https://github.com/marzoukbaig14/gbi-rag.git
cd gbi-rag
uv sync
```

**4. Put the zips in `data/incoming/`.** The GBI documents are under NDA and are not in git: the zips come from the team's shared copy. Copy its `corrections.csv`, `reference/` and `eval/` into `data/` too. `corrections.csv` holds the tag fixes: without it, a few files are sorted into the wrong folder and one gets indexed by mistake. `reference/` has the demo pre-fill, and `eval/` has the eval questions.

```bash
mkdir -p data/incoming
cp /path/to/shared-copy/*.zip data/incoming/
cp -R /path/to/shared-copy/corrections.csv /path/to/shared-copy/reference /path/to/shared-copy/eval data/
```

`data/` is gitignored and is never committed: check that `git status --short` shows nothing under `data/`.

**5. Run discovery, then build the index.** Discovery unzips, catalogs, tags (local Qwen) and sorts the documents; the first run takes about 4 minutes on an M-series Mac. The index build takes under a minute.

```bash
uv run python -m gbi_rag.discovery
uv run python -m gbi_rag.index
```

**6. Run the app**, then open http://localhost:8501:

```bash
uv run streamlit run app/streamlit_app.py
```

The Workspace opens first. Click **Load Wake Tech demo project** in the sidebar to see a pre-filled project, or create your own. The **Ask** page is free chat. Stop the app with Ctrl+C.

**7. Run the eval** (needs `data/eval/gbi_questions.jsonl` from the shared copy; 1 to 2 minutes):

```bash
uv run python -m gbi_rag.eval
```

Answers go to `data/eval/runs/`. Grades aren't in git either: teammates share `grades.csv` directly. Put it in `data/eval/` and run `uv run python -m gbi_rag.eval report` for `results.md` and the chart.

**Shortcut:** after step 4, `./scripts/setup.sh` checks the prerequisites, says what's missing, and runs `uv sync`, the model pull, discovery, the index build and the tests for you.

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
src/gbi_rag/eval.py        run the GBI test questions, score, and report the configs
src/gbi_rag/eval_v2.py     v2 evals: follow-up conversations and evidence pre-check cases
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
AGENTS.md                  rules and layout for anyone (or any coding agent) changing the repo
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
uv run python -m gbi_rag.eval --config v2        # the default; also v1.1, v1.1-nostruct, v1.1+hybrid, v1.1+hybrid-nostruct
uv run python -m gbi_rag.eval followups          # v2: follow-up conversations
uv run python -m gbi_rag.eval evidence           # v2: evidence pre-check cases
uv run python -m gbi_rag.eval report             # after grading into data/eval/grades.csv
```

Results stay in `data/eval/` (NDA). Details: [docs/setup.md](docs/setup.md#evaluation).

## Learn more

- [docs/how-it-works.md](docs/how-it-works.md): how the pipeline works and why it's built this way
- [docs/adr/](docs/adr/): recorded decisions ([0001 RAG stack](docs/adr/0001-rag-stack.md), [0002 local LLM](docs/adr/0002-local-llm.md), [0003 discovery pipeline](docs/adr/0003-discovery-pipeline.md), [0004 v1 ingest and eval](docs/adr/0004-v1-ingest-and-eval.md), [0005 v1.1 polish](docs/adr/0005-v1-1-polish.md), [0006 v2 questionnaire workspace](docs/adr/0006-v2-questionnaire-workspace.md))
