"""Tag documents with the local Qwen model through Ollama, as validated JSON.

Only http://localhost:11434 is used: document text must never leave the machine
(ADR 0002). Results are cached by sha256 so reruns skip files already tagged.
"""

import json
import logging
import os
from pathlib import Path

from gbi_rag import config

log = logging.getLogger(__name__)

OLLAMA_HOST = "http://localhost:11434"
# Bump when the prompt or tag lists change, so cached tags are redone.
PROMPT_VERSION = "1"
SAMPLE_HEAD_CHARS = 4000
SAMPLE_MIDDLE_CHARS = 2000

PROGRAMS = ["NC", "Existing Buildings", "Multifamily", "Interiors", "general", "other", "unknown"]
DOC_TYPES = [
    "questionnaire", "technical reference manual", "FAQ", "user guide", "training",
    "form/template", "policy", "marketing", "project evidence", "other",
]
AREAS = ["project management", "site", "energy", "water", "materials", "emissions", "indoor environment", "other"]

SCHEMA = {
    "type": "object",
    "properties": {
        "program": {"type": "string", "enum": PROGRAMS},
        "doc_type": {"type": "string", "enum": DOC_TYPES},
        "assessment_areas": {"type": "array", "items": {"type": "string", "enum": AREAS}},
        "relevance": {"type": "integer", "minimum": 1, "maximum": 5},
        "summary": {"type": "string"},
    },
    "required": ["program", "doc_type", "assessment_areas", "relevance", "summary"],
}

SYSTEM_PROMPT = f"""You classify documents for a team building an assistant that helps users fill out the
Green Globes certification questionnaire run by the Green Building Initiative (GBI).
Reply with one JSON object only, with these fields:

program: which Green Globes program the document is about. One of: {", ".join(PROGRAMS)}.
  NC = New Construction. "general" = applies to all programs. "unknown" = cannot tell.
doc_type: one of: {", ".join(DOC_TYPES)}.
  "technical reference manual" = official criteria text, questions, points and assessment guidance.
  "project evidence" = documents from a specific building project that prove a credit is met:
  compliance logs, tracking logs, product declarations (EPD, HPD), meeting decks and minutes, reports.
  "policy" = a written policy or plan. "form/template" = a blank or example form to fill in.
  "other" = indexes, manifests, readme files, or anything else.
assessment_areas: the Green Globes areas the document covers, from: {", ".join(AREAS)}. Use [] if none.
relevance: 1 to 5, how much the document helps a user answer a Green Globes questionnaire question.
  5 = states the questions, scoring or required evidence. 4 = detailed evidence or guidance for specific
  questions. 3 = useful background. 2 = barely related. 1 = not useful (file lists, admin).
summary: one sentence, at most 30 words, saying what the document is.
Use only what the document says. Do not guess beyond it."""


def text_sample(text: str, pages_text: list[str] | None) -> str:
    """The start of the document plus a middle page (or the middle of the text), capped."""
    head = text[:SAMPLE_HEAD_CHARS]
    if len(text) <= SAMPLE_HEAD_CHARS + SAMPLE_MIDDLE_CHARS:
        return text
    if pages_text and len(pages_text) >= 3:
        middle = pages_text[len(pages_text) // 2][:SAMPLE_MIDDLE_CHARS]
        label = f"[middle page {len(pages_text) // 2 + 1} of {len(pages_text)}]"
    else:
        mid = len(text) // 2
        middle = text[mid : mid + SAMPLE_MIDDLE_CHARS]
        label = "[middle of the document]"
    return f"{head}\n\n[...]\n\n{label}\n{middle}"


def build_prompt(title: str, file_name: str, sample: str) -> str:
    return f"File name: {file_name}\nTitle: {title}\n\nText sample:\n{sample}\n\nReply with the JSON object."


def _match(value, allowed: list[str]) -> str | None:
    lookup = {a.lower(): a for a in allowed}
    return lookup.get(str(value).strip().lower())


def validate(raw: str) -> tuple[dict | None, str]:
    """Parse and check the model's reply.

    Returns:
        (tags, "") when valid, with enum values normalized to their canonical spelling
        and the summary trimmed to one line; otherwise (None, reason).
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return None, f"not valid JSON: {e}"
    if not isinstance(data, dict):
        return None, "reply is not a JSON object"
    missing = [k for k in SCHEMA["required"] if k not in data]
    if missing:
        return None, f"missing fields: {', '.join(missing)}"
    program = _match(data["program"], PROGRAMS)
    doc_type = _match(data["doc_type"], DOC_TYPES)
    if not program:
        return None, f"program {data['program']!r} is not one of {PROGRAMS}"
    if not doc_type:
        return None, f"doc_type {data['doc_type']!r} is not one of {DOC_TYPES}"
    areas = data["assessment_areas"]
    if not isinstance(areas, list):
        return None, "assessment_areas is not a list"
    matched = [_match(a, AREAS) for a in areas]
    if None in matched:
        return None, f"assessment_areas {areas!r} has values not in {AREAS}"
    try:
        relevance = int(data["relevance"])
    except (TypeError, ValueError):
        return None, f"relevance {data['relevance']!r} is not an integer"
    if not 1 <= relevance <= 5:
        return None, f"relevance {relevance} is not between 1 and 5"
    summary = " ".join(str(data["summary"]).split())
    if not summary:
        return None, "summary is empty"
    return {
        "program": program,
        "doc_type": doc_type,
        "assessment_areas": list(dict.fromkeys(matched)),
        "relevance": relevance,
        "summary": summary[:300],
    }, ""


class TagCache:
    """JSON file of {sha256: {model, prompt_version, status, tags, error, attempts}}."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def get(self, sha256: str, model: str) -> dict | None:
        entry = self.data.get(sha256)
        if entry and entry["status"] == "ok" and entry["model"] == model and entry["prompt_version"] == PROMPT_VERSION:
            return entry
        return None

    def put(self, sha256: str, entry: dict) -> None:
        self.data[sha256] = entry
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        os.replace(tmp, self.path)


def make_client():
    import ollama

    return ollama.Client(host=OLLAMA_HOST)


def tag_document(client, title: str, file_name: str, text: str, pages_text: list[str] | None,
                 model: str = config.LLM_MODEL) -> dict:
    """Ask Qwen for tags, retrying once with the validation error if the reply is bad.

    Returns:
        {model, prompt_version, status ('ok' or 'failed'), tags (dict or None), error, attempts}.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(title, file_name, text_sample(text, pages_text))},
    ]
    error = ""
    for attempt in (1, 2):
        try:
            response = client.chat(
                model=model,
                messages=messages,
                format=SCHEMA,
                options={"temperature": 0, "num_ctx": config.LLM_NUM_CTX},
            )
        except Exception as e:  # connection errors are fatal upstream; anything else counts as a failed try
            if isinstance(e, ConnectionError):
                raise
            error = f"{type(e).__name__}: {e}"
            continue
        raw = response.message.content
        tags, error = validate(raw)
        if tags:
            return {"model": model, "prompt_version": PROMPT_VERSION, "status": "ok", "tags": tags,
                    "error": "", "attempts": attempt}
        log.warning("bad tags for %s (attempt %d): %s", file_name, attempt, error)
        messages += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"That reply was invalid: {error}. Reply again with a corrected JSON object."},
        ]
    return {"model": model, "prompt_version": PROMPT_VERSION, "status": "failed", "tags": None,
            "error": error, "attempts": 2}
