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
- **LLM:** behind a single `generate()` function. Provider TBD, pending GBI's answer on whether NDA content may be sent to hosted APIs.

## Consequences

- Embedding stays local, so document text is not sent anywhere at index time.
- Swapping the LLM provider touches one file.
- More code to write ourselves, but every step of the pipeline is visible and explainable.
