# CLAUDE.md

Guidance for AI coding agents working in this repo.

## Project

gbi-rag is a hand-rolled RAG assistant that answers questions about GBI's Green Globes certification questionnaire, grounded in GBI documents with citations. It is a standalone prototype, not integrated with GBI's platform.

## Rules

- Read `docs/adr/` before writing code. To change a recorded decision, propose a new ADR rather than silently diverging.
- Never commit `data/`, `chroma_db/`, or `.env`.
- Never paste source document text into issues, PRs, or commit messages. The source docs are under NDA.
- The pipeline is hand-rolled. Do not add LangChain or LlamaIndex.
- Small PRs, one feature per branch.
- Implementation is done by agents from designs approved by the humans. Explain non-obvious choices in docs/how-it-works.md.
- Any change to setup, dependencies, commands, or config must update docs/setup.md and README.md in the same commit.

## Layout

- `src/gbi_rag/ingest.py`: load PDFs and chunk with page metadata
- `src/gbi_rag/index.py`: embed and store in Chroma
- `src/gbi_rag/retrieve.py`: top-k similarity search
- `src/gbi_rag/generate.py`: grounded prompt and LLM call
- `src/gbi_rag/config.py`: settings (paths, model names, env vars)
- `src/gbi_rag/discovery/`: unzip, inventory, dedupe, tag (local Qwen), and sort new doc batches (ADR 0003)
- `app/streamlit_app.py`: Streamlit chat UI
- `scripts/setup.sh`, `scripts/setup.ps1`: one-shot setup for Mac/Linux and Windows
- `scripts/run_smoke.py`: run eval questions through ask()
- `docs/setup.md`: full setup guide; `docs/how-it-works.md`: pipeline walkthrough
- `eval/questions.jsonl`: evaluation questions
- `docs/adr/`: architecture decision records
- `data/raw/`: NDA source PDFs (gitignored)
- `data/incoming/`, `data/reference/`: zipped doc batches for discovery, and GBI briefs about the docs (gitignored)
- `data/catalog.csv`, `data/sorted/`, `data/reports/`: discovery outputs (gitignored)
- `chroma_db/`: persisted vector store (gitignored)

## Commands

```bash
uv sync
uv run python -m gbi_rag.discovery   # catalog and sort zips in data/incoming/ (needs Ollama)
uv run python -m gbi_rag.ingest   # preview chunking
uv run python -m gbi_rag.index    # rebuild the index
uv run python -m gbi_rag.generate "question"   # CLI answer + sources
uv run pytest
uv run streamlit run app/streamlit_app.py
```
