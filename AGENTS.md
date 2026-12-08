# AGENTS.md

Guidance for coding agents (and people) working in this repo.

## Project

gbi-rag is a hand-rolled RAG assistant that answers questions about GBI's Green Globes certification questionnaire, grounded in GBI documents with citations. It is a standalone prototype, not integrated with GBI's platform.

## Rules

- Read `docs/adr/` before writing code. To change a recorded decision, propose a new ADR rather than silently diverging.
- Never commit `data/`, `chroma_db/`, or `.env`. Uploaded files and workspace projects never go into the index.
- No AI tool attribution in files, docs, comments or commits.
- Never paste source document text into issues, PRs, or commit messages. The source docs are under NDA.
- The pipeline is hand-rolled. Do not add LangChain or LlamaIndex.
- Small PRs, one feature per branch.
- Implementation follows designs approved by the team. Explain non-obvious choices in docs/how-it-works.md.
- Any change to setup, dependencies, commands, or config must update docs/setup.md and README.md in the same commit.

## Layout

- `src/gbi_rag/textfix.py`: repair garbled PDF text layers with code rules (ADR 0005)
- `src/gbi_rag/ingest.py`: load the sorted corpus; v1 structure-aware and naive chunking (ADR 0004)
- `src/gbi_rag/index.py`: embed and store in Chroma (`gbi_v1`, `gbi_naive`)
- `src/gbi_rag/retrieve.py`: embedding search (optional BM25 hybrid), boosts, per-doc cap, path filter
- `src/gbi_rag/present.py`: source labels, snippets, linked project docs
- `src/gbi_rag/generate.py`: grounded prompt, LLM call (JSON or text), answer validation in code
- `src/gbi_rag/questionnaire.py`: the NC 2021 questionnaire parsed from the manual: options, paths, visibility, score estimate (ADR 0006)
- `src/gbi_rag/workspace.py`: workspace projects (JSON in `data/projects/`), progress, exports
- `src/gbi_rag/conversation.py`: follow-up query rewriting and whole-questionnaire questions
- `src/gbi_rag/evidence.py`: evidence pre-check of an upload against one question (in memory, quotes validated in code)
- `src/gbi_rag/demo.py`: the Wake Tech demo project, built at runtime from `data/reference/demo_prefill.json`
- `src/gbi_rag/eval.py`: eval harness and config report; `src/gbi_rag/eval_v2.py`: follow-up and evidence evals (ADR 0006)
- `src/gbi_rag/config.py`: settings (paths, model names, env vars)
- `src/gbi_rag/discovery/`: unzip, inventory, dedupe, tag (local Qwen), and sort new doc batches (ADR 0003)
- `app/streamlit_app.py`: Streamlit entry with two pages: `app/workspace_page.py` (default) and `app/ask_page.py`; shared pieces in `app/ui.py`, `app/evidence_ui.py`
- `scripts/setup.sh`, `scripts/setup.ps1`: one-shot setup for Mac/Linux and Windows
- `scripts/run_smoke.py`: run eval questions through ask()
- `docs/setup.md`: full setup guide; `docs/how-it-works.md`: pipeline walkthrough
- `eval/questions.jsonl`: v0 smoke-test questions
- `docs/adr/`: architecture decision records
- `data/raw/`: v0 test PDFs, no longer indexed (gitignored)
- `data/eval/`: eval questions, runs, grades, results (gitignored; never copy its content out)
- `data/incoming/`, `data/reference/`: zipped doc batches for discovery, and GBI briefs about the docs (gitignored)
- `data/catalog.csv`, `data/sorted/`, `data/reports/`: discovery outputs (gitignored)
- `data/projects/`: workspace projects saved by the app (gitignored, never indexed)
- `chroma_db/`: persisted vector store (gitignored)

## Commands

```bash
./scripts/setup.sh   # check prerequisites, install, discovery + index once the zips are in data/incoming/
uv sync
uv run python -m gbi_rag.discovery   # catalog and sort zips in data/incoming/ (needs Ollama)
uv run python -m gbi_rag.ingest   # preview chunking
uv run python -m gbi_rag.index    # rebuild the index (--config naive|v1|all)
uv run python -m gbi_rag.generate "question"   # CLI answer + sources
uv run python -m gbi_rag.eval   # eval run (default config v2) -> data/eval/runs/; also `followups`, `evidence`; `eval report` -> results.md
uv run python -m gbi_rag.questionnaire   # parse report: parsed vs header points per credit group
uv run python -m gbi_rag.textfix   # report text-layer fixes and remaining suspicious patterns
uv run pytest
uv run streamlit run app/streamlit_app.py
```
