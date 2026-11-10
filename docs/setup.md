# Setup

> Full setup guide coming in this branch. For now see README.md.

## Setup scripts

Run `./scripts/setup.sh` (Mac/Linux) or `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` (Windows). They check uv and Ollama, run `uv sync`, create `.env`, pull `LLM_MODEL`, download the embedding model, and create `data/raw/`. Safe to re-run.

## Configuration

All settings live in `src/gbi_rag/config.py` and can be overridden in `.env` (copy from `.env.example`, which documents every setting).
The default LLM is `qwen2.5:7b-instruct-q4_K_M` (needs 16 GB+ RAM). On machines with less RAM set `LLM_MODEL=qwen2.5:3b-instruct-q4_K_M` in `.env`.

## Tests

pytest is a dev dependency (installed by `uv sync`). Run the tests with:

```bash
uv run pytest
```

## Build the index

```bash
uv run python -m gbi_rag.index
```

This loads every PDF in `data/raw/`, chunks it, embeds the chunks locally, and rebuilds `chroma_db/` from scratch.

## Ask from the command line

The `ollama` Python package (installed by `uv sync`) talks to the Ollama app, which must be running with the model pulled.

```bash
uv run python -m gbi_rag.generate "How do I register a project?"
```

## Run the app

```bash
uv run streamlit run app/streamlit_app.py
```

Opens a chat UI at http://localhost:8501. If the index is missing or Ollama isn't running, the page says which command to run. Restart the app after rebuilding the index.
