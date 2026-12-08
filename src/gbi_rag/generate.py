"""Grounded prompt construction and the LLM call, plus ask() and a CLI.

naive: the v0 prompt; the model writes file labels itself (ADR 0004).
v1 (ADR 0005): numbered sources [1], [2]; Ollama structured output (JSON schema) or plain text;
every rule that matters is enforced in code after the call: citations must point at a source
that was sent, caveats need a source with caveat metadata, and an unsupported or out-of-scope
answer is replaced by a fixed message plus the closest sources. A question about the project with
no strong project evidence is refused before calling the model.
"""

import json
import os
import re
import sys
import time

from gbi_rag import config
from gbi_rag.present import display_label
from gbi_rag.retrieve import retrieve

REFUSAL = "I couldn't find that in the GBI documents."  # naive (v0) prompt only
NOT_FOUND = "That isn't in the documents we have."
UNSUPPORTED = "I couldn't support an answer with the sources found."
NO_PROJECT_EVIDENCE = "We have no Wake Tech project evidence on this."
PLAIN_NOT_FOUND = "The sources don't answer this."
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

V1_RULES = """You answer questions about Green Globes for New Construction 2021 (NC 2021) and the Wake Tech
project, using ONLY the numbered sources in the user's message. Each source is either the GBI NC 2021
Technical Reference Manual (criteria, questions, points) or Wake Tech project evidence (what the project did).

Rules:
1. Use only what the sources say. Answer for NC 2021 only. Do not use outside knowledge.
2. Lead with the answer in 1 to 3 sentences. Add details after that only if they help.
3. Cite with the source number in square brackets after each sentence, like [2]. Cite each source at most
   once per sentence. Never cite a number that is not in the sources.
4. Quote numbers, units, dates and names exactly as the sources write them. If the question asks for a
   total, give the total.
5. If the sources do not answer the question, say so. Do not guess. A question about what the Wake Tech
   project did needs a Wake Tech source; the manual alone does not answer it.
6. Mention a caveat only when a source you use has a CAVEAT line, and give that source's number.
7. If sources give different figures for the same thing, give the newest by Date and mention the older one.
8. If the question asks two things, answer both. If the sources answer only one part, answer it and say
   which part to ask about separately.
9. A question about which documents to submit, or what proof is needed, is answered by the manual's
   "Recommended Documents" list for that question."""

# Invented examples (question 9.9.9.1 doesn't exist); never built from the test questions (ADR 0005).
EXAMPLE_SOURCES = """Sources:
[1] NC 2021 Manual · 9.9.9.1 · Water Efficiency
Text: Award 4 points when every irrigation controller has a rain sensor.
[2] Irrigation Equipment Log · 2023-01
Text: Controllers C1 and C2 have rain sensors installed."""

JSON_FORMAT = f"""Reply with JSON only: {{"answerable": true or false, "answer": "...", "citations": [source numbers],
"caveats": [{{"text": "...", "source": number}}]}}. If the sources do not answer the question, set answerable to
false and say briefly what is missing.

Example 1
{EXAMPLE_SOURCES}
Question: Do the project's controllers meet the rain sensor question?
Reply: {{"answerable": true, "answer": "Yes. Both controllers, C1 and C2, have rain sensors [2], and the question awards 4 points when every controller has one [1].", "citations": [1, 2], "caveats": []}}

Example 2
{EXAMPLE_SOURCES}
Question: How much did the project spend on irrigation?
Reply: {{"answerable": false, "answer": "The sources don't say what the project spent on irrigation.", "citations": [], "caveats": []}}"""

PLAIN_FORMAT = f"""Reply in plain text: the answer with [n] citations. If the sources do not answer the question,
start your reply with: {PLAIN_NOT_FOUND} For a caveat, add a last sentence starting with "Caveat:" and its
source number.

Example 1
{EXAMPLE_SOURCES}
Question: Do the project's controllers meet the rain sensor question?
Reply: Yes. Both controllers, C1 and C2, have rain sensors [2], and the question awards 4 points when every controller has one [1].

Example 2
{EXAMPLE_SOURCES}
Question: How much did the project spend on irrigation?
Reply: {PLAIN_NOT_FOUND} They don't say what the project spent on irrigation."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
        "caveats": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "source": {"type": "integer"}},
            "required": ["text", "source"],
        }},
    },
    "required": ["answerable", "answer", "citations", "caveats"],
}


def system_prompt_v1(structured: bool | None = None) -> str:
    """v1 rules, the JSON or plain-text reply format with two examples, and the glossary if present.

    The glossary (data/reference/glossary.txt) names project firms from the NDA docs, so it is
    gitignored and loaded at runtime.
    """
    structured = config.STRUCTURED if structured is None else structured
    text = f"{V1_RULES}\n\n{JSON_FORMAT if structured else PLAIN_FORMAT}"
    path = config.ROOT / "data" / "reference" / "glossary.txt"
    return f"{text}\n\nGlossary:\n{path.read_text().strip()}" if path.exists() else text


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
    """v1 user message: numbered sources with a short label, date, origin and any CAVEAT, then the question."""
    blocks = []
    for n, c in enumerate(chunks, start=1):
        origin = "GBI NC 2021 Technical Reference Manual" if c.get("collection") == "nc2021-criteria" \
            else "Wake Tech project evidence"
        lines = [f"[{n}] {display_label(c)}", f"Date: {c.get('document_date') or 'unknown'} | From: {origin}"]
        if c.get("caveat"):
            lines.append(f"CAVEAT: {c['caveat']}")
        lines += ["Text:", c["text"]]
        blocks.append("\n".join(lines))
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def fit_to_context(system: str, question: str, chunks: list[dict], build) -> list[dict]:
    """Drop the lowest-ranked chunks until system + sources + question fit in num_ctx minus the answer reserve."""
    budget = config.LLM_NUM_CTX - config.ANSWER_RESERVE
    kept = list(chunks)
    while kept and estimate_tokens(system) + estimate_tokens(build(question, kept)) > budget:
        kept.pop()
    return kept


def _chat(system: str, user: str, *, schema: dict | None = None, on_token=None,
          history: list[dict] | None = None, followup: list[dict] | None = None) -> tuple[str, dict]:
    """One Ollama call. Streams to on_token(piece) when given. Returns (text, token stats).

    Message order: system, then `history` (earlier turns of the conversation), then the current
    `user` message, then `followup` (turns after it, used by the JSON retry: the bad reply and the
    correction request).
    """
    import ollama

    messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": user},
                *(followup or [])]
    kwargs = {"model": config.LLM_MODEL, "messages": messages,
              "options": {"temperature": config.LLM_TEMPERATURE, "num_ctx": config.LLM_NUM_CTX}}
    if schema:
        kwargs["format"] = schema
    try:
        if on_token:
            parts, last = [], None
            for piece in ollama.chat(**kwargs, stream=True):
                parts.append(piece.message.content)
                on_token(piece.message.content)
                last = piece
            text, response = "".join(parts), last
        else:
            response = ollama.chat(**kwargs)
            text = response.message.content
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
    stats = {"prompt_tokens": getattr(response, "prompt_eval_count", None),
             "answer_tokens": getattr(response, "eval_count", None)}
    return text.strip(), stats


def _generate_ollama(system: str, user: str) -> tuple[str, dict]:
    return _chat(system, user)


def warm_up() -> None:
    """Load the LLM into memory so the first real question isn't slow."""
    _chat("Reply with OK.", "OK?")


def generate_full(question: str, chunks: list[dict], pipeline: str = "naive") -> dict:
    """naive (v0) generation: the model writes file labels itself.

    Returns:
        {"answer", "raw_answer", "used" (chunks that fit the context budget), "prompt_tokens",
        "answer_tokens", "estimated_tokens"}. The answer is the exact REFUSAL if no chunks.
    """
    system, build = SYSTEM_PROMPT, build_prompt
    used = fit_to_context(system, question, chunks, build)
    out = {"answer": REFUSAL, "raw_answer": REFUSAL, "used": used, "prompt_tokens": None, "answer_tokens": None,
           "estimated_tokens": estimate_tokens(system) + estimate_tokens(build(question, used))}
    if not used:
        return out
    if config.LLM_PROVIDER != "ollama":
        raise ValueError(f"Unsupported LLM_PROVIDER '{config.LLM_PROVIDER}'. Only 'ollama' is implemented.")
    answer, stats = _generate_ollama(system, build(question, used))
    out.update(answer=answer, raw_answer=answer, **stats)
    return out


def generate(question: str, chunks: list[dict], pipeline: str = "naive") -> str:
    """naive answer text for the given chunks (see generate_full)."""
    return generate_full(question, chunks, pipeline)["answer"]


# --- v1: parse, validate and render (pure functions, unit-tested) ---

# [2], [1, 3], [1-3], [S2], and small-model variants like [1, CAVEAT] or [Source 2]. Needs a digit.
MARKER_RE = re.compile(
    r"\s?\[\s*((?:S|Source\s*)?\d+(?:\s*(?:[,;]|[-–]|and)\s*(?:(?:S|Source\s*)?\d+|CAVEAT))*)\s*\]",
    re.IGNORECASE)
SEGMENT_RE = re.compile(r"((?<=[.!?])\s+|\n+)")
# A "Caveat:" sentence: ends at . ! or ? followed by whitespace or the end (not the "." in "1.3.8").
CAVEAT_SENTENCE_RE = re.compile(
    r"(?:^|(?<=[.!?\n])\s*)Caveat:\s*[^\n]*?[.!?](?:\s*\[[^\[\]]*\])*(?=\s|$)|(?:^|(?<=[.!?\n])\s*)Caveat:[^\n]*$",
    re.IGNORECASE)


def marker_numbers(inner: str) -> list[int]:
    """'2' -> [2]; '1, 3' -> [1, 3]; '1-3' -> [1, 2, 3] (ranges capped at 10)."""
    out = []
    for part in re.split(r"\s*(?:[,;]|and)\s*", inner):
        nums = [int(n) for n in re.findall(r"\d+", part)]
        if len(nums) == 2 and 0 <= nums[1] - nums[0] <= 10:
            out.extend(range(nums[0], nums[1] + 1))
        else:
            out.extend(nums)
    return out


def group_sources(chunks: list[dict]) -> list[dict]:
    """Merge chunks that would show the same label into one numbered source, in rank order.

    The merged source keeps the first chunk's metadata; its text joins the chunks' texts, and
    "chunks" holds the originals (for the app's full-text view and the eval).
    """
    groups: dict[str, dict] = {}
    for c in chunks:
        key = display_label(c)
        if key not in groups:
            groups[key] = {**c, "chunks": [c]}
        else:
            g = groups[key]
            g["chunks"].append(c)
            g["text"] += "\n\n[…]\n\n" + c["text"].split("\n\n", 1)[-1]
            g["caveat"] = " ".join(dict.fromkeys(x for x in (g.get("caveat"), c.get("caveat")) if x))
    return list(groups.values())


def parse_json_reply(text: str) -> dict | None:
    """The reply as {answerable, answer, citations, caveats}, or None if it doesn't match the schema."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str) \
            or not isinstance(data.get("answerable"), bool):
        return None
    citations = [c for c in data.get("citations") or [] if isinstance(c, int) and not isinstance(c, bool)]
    caveats = [c for c in data.get("caveats") or []
               if isinstance(c, dict) and isinstance(c.get("text"), str) and c["text"].strip()]
    return {"answerable": data["answerable"], "answer": data["answer"].strip(), "citations": citations,
            "caveats": caveats}


def parse_plain_reply(text: str) -> dict:
    """A plain-text reply in the same shape as a JSON one. Caveat sentences are pulled out of the answer."""
    text = text.strip()
    refused = text.lower().startswith((PLAIN_NOT_FOUND.lower().rstrip("."), REFUSAL.lower().rstrip("."),
                                       NOT_FOUND.lower().rstrip(".")))
    caveats = []
    for m in CAVEAT_SENTENCE_RE.finditer(text):
        nums = [n for inner in MARKER_RE.findall(m.group(0)) for n in marker_numbers(inner)]
        sentence = MARKER_RE.sub("", m.group(0)).strip()
        caveats.append({"text": re.sub(r"(?i)^caveat:\s*", "", sentence), "source": nums[0] if nums else 0})
    answer = CAVEAT_SENTENCE_RE.sub("", text).strip()
    if not answer:  # the model put its whole answer in a "Caveat:" sentence; keep it as the answer
        answer, caveats = re.sub(r"(?i)^caveat:\s*", "", text), []
    return {"answerable": not refused, "answer": answer, "citations": [], "caveats": caveats}


def what_we_have(chunks: list[dict], n: int = 3) -> str:
    labels = list(dict.fromkeys(display_label(c) for c in chunks))[:n]
    return f"The closest sources we have: {'; '.join(labels)}." if labels else ""


def finalize(reply: dict, used: list[dict], project_question: bool = False) -> dict:
    """Enforce the citation and caveat rules on a parsed reply and renumber citations [1], [2], ...

    Args:
        reply: {answerable, answer, citations, caveats} with source numbers as sent (1-based in used).
        used: The sources that were in the prompt, in prompt order.
        project_question: the question asks what the project did, so an answer citing no Wake Tech
            evidence is not supported (the manual alone can't say what the project did).

    Returns:
        {"status": "answered" | "not_found" | "unsupported", "answer": display text,
         "cited": chunks in display order, "model_caveats": [{"text", "chunk"}] (validated)}
    """
    valid = range(1, len(used) + 1)
    if not reply["answerable"]:
        return {"status": "not_found", "answer": f"{NOT_FOUND} {what_we_have(used)}".strip(), "cited": [],
                "model_caveats": []}
    order: list[int] = []  # prompt numbers in order of first citation

    def renumber_segment(segment: str) -> str:
        seen = set()

        def repl(m: re.Match) -> str:
            out = []
            for n in marker_numbers(m.group(1)):
                if n not in valid or n in seen:
                    continue
                seen.add(n)
                if n not in order:
                    order.append(n)
                out.append(f"[{order.index(n) + 1}]")
            return (" " + "".join(out)) if out else ""

        return MARKER_RE.sub(repl, segment)

    text = "".join(renumber_segment(part) if i % 2 == 0 else part
                   for i, part in enumerate(SEGMENT_RE.split(reply["answer"])))
    text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip()
    for n in reply["citations"]:
        if n in valid and n not in order:
            order.append(n)
    caveats, seen_caveats = [], set()
    for cav in reply["caveats"]:
        n = cav.get("source")
        text_key = cav["text"].strip().lower()
        if text_key in seen_caveats:  # the same caveat once, even if several sources carry it
            continue
        if n in valid and used[n - 1].get("caveat"):  # only a source with caveat metadata supports one
            seen_caveats.add(text_key)
            if n not in order:
                order.append(n)
            caveats.append({"text": cav["text"].strip(), "chunk": used[n - 1], "number": order.index(n) + 1})
    if not order:
        return {"status": "unsupported", "answer": f"{UNSUPPORTED} {what_we_have(used)}".strip(), "cited": [],
                "model_caveats": []}
    if project_question and not any(used[n - 1].get("collection") == "wake-tech-evidence" for n in order):
        return {"status": "not_found", "cited": [], "model_caveats": [],
                "answer": f"{NOT_FOUND} {NO_PROJECT_EVIDENCE} {what_we_have(used)}".strip()}
    for cav in caveats:
        text += f"\n\nCaveat: {cav['text'].rstrip()} [{cav['number']}]"
    return {"status": "answered", "answer": text, "cited": [used[n - 1] for n in order], "model_caveats": caveats}


PROJECT_RE = re.compile(r"\bWake Tech\b|\bWTCC\b|\b(?:the|this|our) project\b|\bproject's\b", re.IGNORECASE)


def needs_project_evidence(question: str) -> bool:
    return bool(PROJECT_RE.search(question))


def has_project_evidence(chunks: list[dict], min_cosine: float | None = None) -> bool:
    threshold = config.EVIDENCE_MIN_COSINE if min_cosine is None else min_cosine
    return any(c.get("collection") == "wake-tech-evidence" and (c.get("cosine") or 0) >= threshold for c in chunks)


def generate_v1(question: str, chunks: list[dict], structured: bool | None = None, on_token=None,
                history: list[dict] | None = None) -> dict:
    """v1 answer: code refusal check, LLM call (JSON with one retry, else plain text), then finalize.

    Returns:
        finalize()'s dict plus "mode" ("json", "text", "json->text" fallback, "code-refusal",
        "no-sources"), "raw_answer", "used", "prompt_tokens", "answer_tokens", "estimated_tokens".
    """
    structured = config.STRUCTURED if structured is None else structured
    system = system_prompt_v1(structured)
    used = group_sources(fit_to_context(system, question, chunks, build_prompt_v1))
    out = {"used": used, "prompt_tokens": None, "answer_tokens": None, "raw_answer": "",
           "estimated_tokens": estimate_tokens(system) + estimate_tokens(build_prompt_v1(question, used))}
    if not used:
        return {**out, "mode": "no-sources", "status": "not_found", "answer": NOT_FOUND, "cited": [],
                "model_caveats": []}
    if needs_project_evidence(question) and not has_project_evidence(used):
        manual = [c for c in used if c.get("collection") == "nc2021-criteria"]
        return {**out, "mode": "code-refusal", "status": "not_found", "cited": [], "model_caveats": [],
                "answer": f"{NOT_FOUND} {NO_PROJECT_EVIDENCE} {what_we_have(manual or used)}".strip()}
    if config.LLM_PROVIDER != "ollama":
        raise ValueError(f"Unsupported LLM_PROVIDER '{config.LLM_PROVIDER}'. Only 'ollama' is implemented.")
    user = build_prompt_v1(question, used)
    reply, mode = None, "text"
    if structured:
        raw, stats = _chat(system, user, schema=ANSWER_SCHEMA, history=history)
        reply, mode = parse_json_reply(raw), "json"
        if reply is None:  # retry once, telling the model what went wrong
            raw, stats = _chat(system, user, schema=ANSWER_SCHEMA, history=history, followup=[
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "That was not valid JSON for the schema. Reply with only the JSON object."}])
            reply = parse_json_reply(raw)
        if reply is None:  # fall back to plain text
            system = system_prompt_v1(False)
            mode = "json->text"
    if reply is None:
        raw, stats = _chat(system, user, on_token=on_token, history=history)
        reply = parse_plain_reply(raw)
    return {**out, **stats, "raw_answer": raw, "mode": mode,
            **finalize(reply, used, project_question=needs_project_evidence(question))}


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


def answer_words(answer: str) -> int:
    """Words in an answer, not counting citation markers or labels."""
    text = LABEL_RE.sub(" ", MARKER_RE.sub(" ", answer))
    return len(re.findall(r"[^\W_][\w'’.-]*", text))


def ask(question: str, k: int = config.TOP_K, pipeline: str = config.PIPELINE, focus: str | None = None,
        structured: bool | None = None, on_token=None, history: list[dict] | None = None,
        about: str | None = None) -> dict:
    """Retrieve then generate.

    Args:
        on_token: v1 plain-text mode only: called with each piece of the answer as it streams.
        history: earlier turns, [{"role": "user"|"assistant", "content": str}], oldest first (v1).
            A context-dependent message is rewritten into a standalone search query from them
            (ADR 0006); the model sees the history before the current question.
        about: the exact question number on screen (Workspace), defaulting to `focus`. A message
            that points back ("this question", "it") without a number of its own is tied to it.

    Returns:
        {"answer", "status" ("answered", "not_found", "unsupported"), "mode", "sources" (v1: cited
        chunks in [n] order; naive: chunks sent), "retrieved" (top k), "used" (chunks sent), "cited"
        (labels of cited chunks), "caveats" (caveat metadata of cited chunks, for app warnings),
        "model_caveats" (validated caveats in the answer), "words", "prompt_tokens",
        "estimated_tokens", "latency_s"}
    """
    start = time.perf_counter()
    search_query = question
    if pipeline != "naive":
        from gbi_rag import conversation

        meta = conversation.meta_answer(question)
        if meta:
            return {"answer": meta, "status": "meta", "mode": "code-meta", "sources": [], "used": [], "cited": [],
                    "caveats": [], "model_caveats": [], "retrieved": [], "raw_answer": meta,
                    "words": answer_words(meta), "prompt_tokens": None, "estimated_tokens": 0,
                    "search_query": question, "latency_s": round(time.perf_counter() - start, 2)}
        history = conversation.trim_history(history)
        if conversation.needs_rewrite(question, history):
            search_query = conversation.rewrite_query(question, history, focus=about or focus)
    model_question = question
    target = about or focus
    if pipeline != "naive" and target and search_query == question and conversation.points_back(question):
        text = conversation.question_text(target)
        search_query = f"{question} (question {target}{': ' + text[:150] if text else ''})"
        model_question = (f"{question}\n(\"This question\" means NC 2021 question {target}"
                          + (f": \"{text[:300]}\"" if text else "") + ".)")
    chunks = retrieve(search_query, k, pipeline=pipeline, focus=focus)
    if pipeline == "naive":
        out = generate_full(question, chunks, pipeline)
        answer = out["answer"]
        result = {"answer": answer, "status": "not_found" if answer.strip().startswith(REFUSAL) else "answered",
                  "mode": "text", "sources": out["used"], "used": out["used"], "cited": cited_labels(answer),
                  "caveats": caveats_for(answer, out["used"]), "model_caveats": []}
    else:
        out = generate_v1(model_question, chunks, structured=structured, on_token=on_token, history=history or None)
        cited = out["cited"]
        result = {"answer": out["answer"], "status": out["status"], "mode": out["mode"], "sources": cited,
                  "used": out["used"], "cited": [label(c) for c in cited],
                  "caveats": list(dict.fromkeys(c["caveat"] for c in cited if c.get("caveat"))),
                  "model_caveats": out["model_caveats"]}
    return {**result, "retrieved": chunks, "raw_answer": out["raw_answer"], "words": answer_words(result["answer"]),
            "prompt_tokens": out["prompt_tokens"], "estimated_tokens": out["estimated_tokens"],
            "search_query": search_query, "latency_s": round(time.perf_counter() - start, 2)}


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
    for n, c in enumerate(result["sources"], 1):
        print(f" [{n}] {display_label(c)}  score={c['score']:.3f}")
    for caveat in result["caveats"]:
        print(f"Warning: {caveat}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
