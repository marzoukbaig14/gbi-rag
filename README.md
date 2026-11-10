# gbi-rag

A hand-rolled retrieval-augmented generation (RAG) assistant that answers questions about GBI's Green Globes certification questionnaire. Answers are grounded in GBI documents and include citations (source file and page). This is a standalone prototype and is not integrated with GBI's platform.

## Setup

Fastest path: `./scripts/setup.sh` (Mac/Linux) or `scripts\setup.ps1` (Windows) checks uv and Ollama, installs packages, pulls the model, and creates `.env` and `data/raw/`. Manual steps:

```bash
git clone https://github.com/marzoukbaig14/gbi-rag.git
cd gbi-rag
uv sync
mkdir -p data/raw
cp .env.example .env   # every setting is documented inside; defaults work as-is
```

Settings (paths, chunking, top-k, LLM model) are in `src/gbi_rag/config.py` and overridable in `.env`. The default LLM is a local Qwen 2.5 7B model served by Ollama; see [docs/setup.md](docs/setup.md) and [ADR 0002](docs/adr/0002-local-llm.md).

## Source documents (NDA)

GBI source documents are under NDA and are **not** stored in git. They are shared with the team separately; put the PDFs in `data/raw/`. `data/` and `chroma_db/` (the vector store, which contains chunk text) are both gitignored.

## Run

```bash
# Preview loading and chunking (no index written)
uv run python -m gbi_rag.ingest

# Load PDFs from data/raw/, chunk, embed, and (re)build the index
uv run python -m gbi_rag.index

# Run the tests
uv run pytest

# Ask one question from the command line (Ollama must be running)
uv run python -m gbi_rag.generate "How do I register a project?"

# Start the chat UI at http://localhost:8501 (restart it after rebuilding the index)
uv run streamlit run app/streamlit_app.py
```
