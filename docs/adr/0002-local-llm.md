# ADR 0002: Local LLM via Ollama

Status: Accepted

## Context

- In RAG the LLM does not need to know the subject. It only reads the retrieved chunks and summarizes them with citations, so a frontier model is not required.
- The source documents are under NDA and may not be allowed on hosted APIs.
- The team has no API budget.
- The setup must be free and reproducible on each teammate's laptop.

## Decision

- Use **Ollama** to serve a quantized **Qwen 2.5 instruct** model locally:
  - `qwen2.5:7b-instruct-q4_K_M` on machines with 16 GB RAM or more. **This is the default.**
  - `qwen2.5:3b-instruct-q4_K_M` on machines with less than 16 GB.
- Call it through the `ollama` Python package, behind the single `generate()` function in `src/gbi_rag/generate.py`.
- Provider and model are set in `.env` (`LLM_PROVIDER`, `LLM_MODEL`).
- Hosted APIs remain a possible later provider, added as another branch on `LLM_PROVIDER`.

## Consequences

- No cost.
- NDA safe: document text never leaves the machine, at index time or at query time.
- Weaker than frontier models: citation formatting and refusals may be less reliable. If so, tune the prompt, or move from 3B to 7B.
- Requires installing the Ollama app separately (it is not a pip package).
