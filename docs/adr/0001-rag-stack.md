# ADR 0001: RAG stack

Status: Accepted

## Context

- Two-person student team.
- We need a simple, explainable prototype.
- Source documents are under NDA.
- There is no historical project data to train or tune on.

## Decision

- **Language and tooling:** Python 3.12, managed with uv.
- **PDF parsing:** pypdf.
- **Embeddings:** local model `BAAI/bge-small-en-v1.5` via sentence-transformers.
- **Vector store:** Chroma, persisted to `chroma_db/`.
- **Pipeline:** hand-rolled (no LangChain or LlamaIndex).
- **UI:** Streamlit.
- **LLM:** behind a single `generate()` function. Provider decided in [ADR 0002](0002-local-llm.md): a local quantized Qwen 2.5 model served by Ollama.

## Consequences

- Embedding stays local, so document text is not sent anywhere at index time.
- Swapping the LLM provider touches one file.
- More code to write ourselves, but every step of the pipeline is visible and explainable.
