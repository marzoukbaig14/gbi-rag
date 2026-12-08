"""Grounded prompt construction and the LLM call, plus ask() and a CLI.

Two prompt styles (ADR 0004): "naive" is the v0 prompt; "v1" adds a glossary, per-source
dates and caveats, and rules for caveats and disagreeing sources.
"""

import os
import re
import sys
import time

from gbi_rag import config
from gbi_rag.retrieve import retrieve

REFUSAL = "I couldn't find that in the GBI documents."

# v0 / naive prompt. Kept short and explicit: small local models follow a few clear rules better than many.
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

V1_RULES = f"""You answer questions about GBI's Green Globes for New Construction 2021 (NC 2021) program and the
Wake Tech project's certification documents, using ONLY the sources provided.
Each source is either the GBI NC 2021 Technical Reference Manual (criteria, questions, points) or Wake Tech
project evidence (what this project actually did).
Rules:
1. Use only facts stated in the sources. Do not use outside knowledge.
2. Cite every claim: right after the sentence, put the number of the source it comes from in brackets,
   for example [S2]. Use one number per bracket: write [S1] [S3], never [S1, S3]. Cite only sources you use.
3. If nothing in the sources answers the question, reply exactly: {REFUSAL}
   Do not add that sentence to an answer you gave. A question about what Wake Tech did needs Wake Tech
   evidence; the manual alone does not answer it.
4. If a source you use has a CAVEAT line, add one sentence that starts with "Caveat:" saying what it is
   (for example the values were transcribed, a document has expired, or two documents conflict).
5. If sources give different figures for the same thing, give the newest (by Date) and also mention the
   older figure and its date.
6. Be concise.

Example of the citation style:
The log lists four certified products [S2]. The credit is worth 3 points [S1]."""


def system_prompt_v1() -> str:
    """V1 rules plus the data guide's glossary, if data/reference/glossary.txt exists (NDA, gitignored)."""
    path = config.ROOT / "data" / "reference" / "glossary.txt"
    if not path.exists():
        return V1_RULES
    return f"{V1_RULES}\n\nGlossary:\n{path.read_text().strip()}"


# Matches labels for any source file: [file.pdf], [file.pdf p.3], [file.pdf pp.A-B §2.2.1.5], and the
# combined page forms small models sometimes emit anyway: [file.pdf p.3, p.4] and [file.pdf p.3-5].
# p. ranges are expanded into one label per page; pp. ranges (manual page spans) are kept whole.
LABEL_RE = re.compile(
    r"\[(?:Source:\s*)?([^\[\]]+?\.(?:pdf|png|jpe?g|xlsx?|docx?|md|csv))"
    r"(?:\s+(p\.\d+(?:\s*[,\-–]\s*(?:p\.)?\d+)*))?"
    r"(?:\s+(pp\.\d+\s*[-–]\s*\d+))?"
    r"(?:\s+(§\s?[\w.]+))?\]",
    re.IGNORECASE,
)
# Conservative token estimate for budgeting (English prose is ~4 chars/token; tables and numbers less).
CHARS_PER_TOKEN = 3
# A cited p. range wider than this is not expanded page by page (e.g. a hallucinated p.1-100).
MAX_PAGE_RANGE = 20


class LLMNotReadyError(RuntimeError):
    """The LLM backend is unreachable or the model is not available."""


def label(chunk: dict) -> str:
    """Citation label for a chunk: source file plus page marker, or manual page span and question.

    Examples: [Flooring Log.pdf], [EPD.pdf p.3],
    [Green_Globes_..._Manual.pdf pp.A-B §2.2.1.5]. v0 chunks with "source" still work.
    """
    file = chunk.get("source_file") or chunk.get("source")
    parts = [file]
    if chunk.get("page") not in (None, ""):
        parts.append(f"p.{chunk['page']}")
    elif chunk.get("source_pages"):
        parts.append(f"pp.{chunk['source_pages']}")
    if chunk.get("question"):
        parts.append(f"§{chunk['question']}")
    return f"[{' '.join(parts)}]"


def build_prompt(question: str, chunks: list[dict]) -> str:
    """naive / v0 user message: each chunk under its label, then the question."""
    sources = "\n\n".join(f"{label(c)}\n{c['text']}" for c in chunks)
    return (
        f"Sources:\n\n{sources}\n\nQuestion: {question}\n\n"
        "Answer using only the sources. Put a source label after every sentence or list item."
    )


def build_prompt_v1(question: str, chunks: list[dict]) -> str:
    """v1 user message: each chunk under its label with its date, origin and any CAVEAT."""
    blocks = []
    for n, c in enumerate(chunks, start=1):
        origin = "GBI NC 2021 Technical Reference Manual" if c.get("collection") == "nc2021-criteria" \
            else "Wake Tech project evidence"
        lines = [f"[S{n}] {label(c)}", f"Date: {c.get('document_date') or 'unknown'} | From: {origin}"]
        if c.get("caveat"):
            lines.append(f"CAVEAT: {c['caveat']}")
        lines += ["Text:", c["text"]]
        blocks.append("\n".join(lines))
    sources = "\n\n".join(blocks)
    return (
        f"Sources:\n\n{sources}\n\nQuestion: {question}\n\n"
        "Answer using only the sources. After every sentence or list item, put its source number, like [S1]. "
        'If a source you use has a CAVEAT, add a sentence starting with "Caveat:".'
    )


SOURCE_REF_RE = re.compile(r"\[\s*(S\d+(?:\s*[,;&]\s*(?:and\s+)?S\d+)*)\s*\]", re.IGNORECASE)


def render_citations(answer: str, chunks: list[dict]) -> str:
    """Replace [S2] (and [S1, S3]) with the real labels of those chunks; unknown numbers stay as written."""

    def repl(m: re.Match) -> str:
        out = []
        for ref in re.findall(r"S(\d+)", m.group(1), re.IGNORECASE):
            i = int(ref) - 1
            out.append(label(chunks[i]) if 0 <= i < len(chunks) else f"[S{ref}]")
        return " ".join(out)

    return SOURCE_REF_RE.sub(repl, answer)


PROMPTS = {"naive": (lambda: SYSTEM_PROMPT, build_prompt), "v1": (system_prompt_v1, build_prompt_v1)}


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def fit_to_context(system: str, question: str, chunks: list[dict], build) -> list[dict]:
    """Drop the lowest-ranked chunks until system + sources + question fit in num_ctx minus the answer reserve."""
    budget = config.LLM_NUM_CTX - config.ANSWER_RESERVE
    kept = list(chunks)
    while kept and estimate_tokens(system) + estimate_tokens(build(question, kept)) > budget:
        kept.pop()
    return kept


def _generate_ollama(system: str, user: str) -> tuple[str, dict]:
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
    stats = {"prompt_tokens": response.prompt_eval_count, "answer_tokens": response.eval_count}
    return response.message.content.strip(), stats


def generate_full(question: str, chunks: list[dict], pipeline: str = config.PIPELINE) -> dict:
    """Answer from the given chunks only, with citations, and report what was sent.

    Returns:
        {"answer" (v1: [S2] references replaced by real labels), "raw_answer" (as the model wrote it),
        "used" (chunks that fit the context budget), "prompt_tokens" (from Ollama, or
        None), "answer_tokens", "estimated_tokens"}. The answer is the exact REFUSAL if no chunks.

    Raises:
        LLMNotReadyError: if the LLM backend is unreachable or the model is missing.
    """
    system_fn, build = PROMPTS[pipeline]
    system = system_fn()
    used = fit_to_context(system, question, chunks, build)
    out = {"answer": REFUSAL, "raw_answer": REFUSAL, "used": used, "prompt_tokens": None, "answer_tokens": None,
           "estimated_tokens": estimate_tokens(system) + estimate_tokens(build(question, used))}
    if not used:
        return out
    if config.LLM_PROVIDER != "ollama":
        raise ValueError(f"Unsupported LLM_PROVIDER '{config.LLM_PROVIDER}'. Only 'ollama' is implemented.")
    answer, stats = _generate_ollama(system, build(question, used))
    out["raw_answer"] = answer
    out["answer"] = render_citations(answer, used) if pipeline == "v1" else answer
    out.update(stats)
    return out


def generate(question: str, chunks: list[dict], pipeline: str = config.PIPELINE) -> str:
    """Answer the question from the given chunks only, with citations.

    Args:
        question: The user's question.
        chunks: Retrieved chunks (dicts with text and citation metadata).
        pipeline: "v1" or "naive" prompt style.

    Returns:
        The model's answer, or the exact REFUSAL string if nothing was retrieved.

    Raises:
        LLMNotReadyError: if the LLM backend is unreachable or the model is missing.
    """
    return generate_full(question, chunks, pipeline)["answer"]


def _expand_pages(pages: str) -> list[int]:
    """'p.3, p.4' -> [3, 4]; 'p.19-21' -> [19, 20, 21]."""
    out = []
    for part in re.split(r"\s*,\s*", pages):
        nums = [int(n) for n in re.findall(r"\d+", part)]
        if len(nums) == 2 and re.search(r"[\-–]", part) and 0 <= nums[1] - nums[0] <= MAX_PAGE_RANGE:
            out.extend(range(nums[0], nums[1] + 1))
        else:
            out.extend(nums)
    return out


def cited_labels(answer: str) -> list[str]:
    """Unique citation labels in the answer, in order of first appearance, normalized."""
    seen = []
    for file, pages, span, section in LABEL_RE.findall(answer):
        tail = [x.replace(" ", "") for x in (span, section) if x]
        page_labels = [f"p.{p}" for p in _expand_pages(pages)] if pages else [None]
        for page in page_labels:
            lbl = "[" + " ".join([file, *([page] if page else []), *tail]) + "]"
            if lbl not in seen:
                seen.append(lbl)
    return seen


def caveats_for(answer: str, chunks: list[dict]) -> list[str]:
    """Distinct caveats of the chunks the answer cites (none for a refusal)."""
    if answer.strip() == REFUSAL:
        return []
    cited = set(cited_labels(answer))
    return list(dict.fromkeys(c["caveat"] for c in chunks if c.get("caveat") and label(c) in cited))


def ask(question: str, k: int = config.TOP_K, pipeline: str = config.PIPELINE, focus: str | None = None) -> dict:
    """Retrieve then generate.

    Returns:
        {"answer", "sources" (chunks sent to the LLM), "retrieved" (all top-k), "cited" (labels the
        answer cites), "caveats" (of cited chunks), "prompt_tokens", "estimated_tokens",
        "latency_s" (retrieval + generation)}
    """
    start = time.perf_counter()
    chunks = retrieve(question, k, pipeline=pipeline, focus=focus)
    out = generate_full(question, chunks, pipeline)
    answer = out["answer"]
    return {
        "answer": answer,
        "sources": out["used"],
        "retrieved": chunks,
        "cited": cited_labels(answer),
        "caveats": caveats_for(answer, out["used"]),
        "prompt_tokens": out["prompt_tokens"],
        "estimated_tokens": out["estimated_tokens"],
        "latency_s": round(time.perf_counter() - start, 2),
    }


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
    for caveat in result["caveats"]:
        print(f"Caveat: {caveat}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
