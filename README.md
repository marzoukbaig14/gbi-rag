# gbi-rag

A hand-rolled retrieval-augmented generation (RAG) assistant that answers questions about GBI's Green Globes certification questionnaire. Answers are grounded in GBI documents and cite the source file and page, for example `[ggp-nc-section6.pdf p.19]`. Everything runs locally: embeddings with sentence-transformers, vectors in Chroma, and the LLM (Qwen 2.5 7B) served by Ollama, so document text never leaves your machine. This is a standalone prototype and is not integrated with GBI's platform.

## Quickstart (Mac)

Prerequisites: [uv](https://docs.astral.sh/uv/) and the [Ollama app](https://ollama.com/download) installed and running.

```bash
gh repo clone marzoukbaig14/gbi-rag && cd gbi-rag
./scripts/setup.sh
cp /path/to/gbi-pdfs/*.pdf data/raw/     # NDA docs, shared outside git; never commit them
uv run python -m gbi_rag.index
uv run streamlit run app/streamlit_app.py   # then open http://localhost:8501
```

**Windows, Linux, verify steps, settings, and troubleshooting: see [docs/setup.md](docs/setup.md).**

## Project layout

```
src/gbi_rag/config.py      settings with defaults, overridable in .env
src/gbi_rag/ingest.py      load PDFs and chunk with page metadata
src/gbi_rag/index.py       embed chunks locally and store in Chroma
src/gbi_rag/retrieve.py    top-k similarity search
src/gbi_rag/generate.py    grounded prompt, Ollama call, ask(), and CLI
app/streamlit_app.py       Streamlit chat UI
scripts/setup.sh           setup for Mac and Linux
scripts/setup.ps1          setup for Windows
scripts/run_smoke.py       ask every eval question and print answers and citations
eval/questions.jsonl       smoke-test questions
tests/                     pytest unit tests
docs/setup.md              full setup guide
docs/how-it-works.md       plain-English walkthrough of the pipeline
docs/adr/                  architecture decision records
.streamlit/config.toml     Streamlit settings (localhost only, headless, no usage stats)
data/raw/                  NDA source PDFs (gitignored)
chroma_db/                 vector index (gitignored)
```

## Learn more

- [docs/how-it-works.md](docs/how-it-works.md): how the pipeline works and why it's built this way
- [docs/adr/](docs/adr/): recorded decisions ([0001 RAG stack](docs/adr/0001-rag-stack.md), [0002 local LLM](docs/adr/0002-local-llm.md))
