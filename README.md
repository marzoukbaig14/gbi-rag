# gbi-rag

A hand-rolled retrieval-augmented generation (RAG) assistant that answers questions about GBI's Green Globes certification questionnaire. Answers are grounded in GBI documents and include citations (source file and page). This is a standalone prototype and is not integrated with GBI's platform.

## Setup

```bash
git clone https://github.com/marzoukbaig14/gbi-rag.git
cd gbi-rag
uv sync
mkdir -p data/raw
cp .env.example .env   # then fill in LLM_PROVIDER and LLM_API_KEY
```

## Source documents (NDA)

GBI source documents are under NDA and are **not** stored in git. They are shared with the team separately; put the PDFs in `data/raw/`. `data/` and `chroma_db/` (the vector store, which contains chunk text) are both gitignored.

## Run

```bash
# Load PDFs from data/raw/, chunk, and index
uv run python -m gbi_rag.ingest

# Start the chat UI
uv run streamlit run app/streamlit_app.py
```
