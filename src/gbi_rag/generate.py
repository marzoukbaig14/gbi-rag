"""Grounded prompt construction and the LLM call, plus ask() and a CLI."""

import os
import re
import sys

from gbi_rag import config
from gbi_rag.retrieve import retrieve

REFUSAL = "I couldn't find that in the GBI documents."

# Kept short and explicit: small local models follow a few clear rules better than many.
SYSTEM_PROMPT = f"""You answer questions about the GBI Green Globes program using ONLY the sources provided.
Rules:
1. Use only facts stated in the sources. Do not use outside knowledge.
2. Cite every claim: put its source label right after the sentence, exactly as given, for example [ggp-nc-section6.pdf p.36].
   Use one label per bracket. Write [a.pdf p.3] [a.pdf p.4], never [a.pdf p.3, p.4] or [a.pdf p.3-4].
3. If the sources do not contain the answer, reply exactly: {REFUSAL}
4. Be concise.

Example of the citation style:
1. Log in to the portal [guide.pdf p.4].
2. Select "Register Project" [guide.pdf p.5]."""

# Matches [file.pdf p.3] and the combined forms small models sometimes emit anyway:
# [file.pdf p.3, p.4] and [file.pdf p.3-5].
LABEL_RE = re.compile(r"\[([^\[\]]+?\.pdf) (p\.\d+(?:\s*[,\-–]\s*(?:p\.)?\d+)*)\]")


class LLMNotReadyError(RuntimeError):
    """The LLM backend is unreachable or the model is not available."""


def label(chunk: dict) -> str:
    """Citation label for a chunk, e.g. [ggp-nc-section6.pdf p.36]."""
    return f"[{chunk['source']} p.{chunk['page']}]"


def build_prompt(question: str, chunks: list[dict]) -> str:
    """User message: each chunk under its label, then the question."""
    sources = "\n\n".join(f"{label(c)}\n{c['text']}" for c in chunks)
    return (
        f"Sources:\n\n{sources}\n\nQuestion: {question}\n\n"
        "Answer using only the sources. Put a source label after every sentence or list item."
    )


def _generate_ollama(system: str, user: str) -> str:
    import ollama

    try:
        response = ollama.chat(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options={"temperature": config.LLM_TEMPERATURE, "num_ctx": config.LLM_NUM_CTX},
        )
    except ConnectionError as e:
        raise LLMNotReadyError(
            f"Can't reach Ollama at {os.getenv('OLLAMA_HOST', 'http://localhost:11434')}. Start the Ollama app "
            "(or run `ollama serve`) and try again."
        ) from e
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise LLMNotReadyError(
                f"Ollama model '{config.LLM_MODEL}' is not installed. "
                f"Run: ollama pull {config.LLM_MODEL}"
            ) from e
        raise
    return response.message.content.strip()


def generate(question: str, chunks: list[dict]) -> str:
    """Answer the question from the given chunks only, with citations.

    Args:
        question: The user's question.
        chunks: Retrieved chunks (dicts with text, source, page).

    Returns:
        The model's answer, or the exact REFUSAL string if nothing was retrieved.

    Raises:
        LLMNotReadyError: if the LLM backend is unreachable or the model is missing.
    """
    if not chunks:
        return REFUSAL
    user = build_prompt(question, chunks)
    if config.LLM_PROVIDER == "ollama":
        return _generate_ollama(SYSTEM_PROMPT, user)
    raise ValueError(f"Unsupported LLM_PROVIDER '{config.LLM_PROVIDER}'. Only 'ollama' is implemented.")


def _expand_pages(pages: str) -> list[int]:
    """'p.3, p.4' -> [3, 4]; 'p.19-21' -> [19, 20, 21]."""
    out = []
    for part in re.split(r"\s*,\s*", pages):
        nums = [int(n) for n in re.findall(r"\d+", part)]
        if len(nums) == 2 and re.search(r"[\-–]", part):
            out.extend(range(nums[0], nums[1] + 1))
        else:
            out.extend(nums)
    return out


def cited_labels(answer: str) -> list[str]:
    """Unique citation labels in the answer, in order of first appearance."""
    seen = []
    for source, pages in LABEL_RE.findall(answer):
        for page in _expand_pages(pages):
            lbl = f"[{source} p.{page}]"
            if lbl not in seen:
                seen.append(lbl)
    return seen


def ask(question: str, k: int = config.TOP_K) -> dict:
    """Retrieve then generate.

    Returns:
        {"answer": str, "sources": retrieved chunks, "cited": labels the answer cites}
    """
    chunks = retrieve(question, k)
    answer = generate(question, chunks)
    return {"answer": answer, "sources": chunks, "cited": cited_labels(answer)}


def main(argv: list[str]) -> int:
    from gbi_rag.retrieve import IndexNotReadyError

    if not argv:
        print('Usage: uv run python -m gbi_rag.generate "your question"', file=sys.stderr)
        return 2
    try:
        result = ask(" ".join(argv))
    except (IndexNotReadyError, LLMNotReadyError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(result["answer"])
    print("\nSources:")
    for c in result["sources"]:
        mark = "*" if label(c) in result["cited"] else " "
        print(f" {mark} {label(c)}  score={c['score']:.3f}")
    print("(* = cited in the answer)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
