"""Follow-up handling for chat (ADR 0006).

- `needs_rewrite`: is the message context-dependent ("what proof does this need?")?
- `rewrite_query`: turn it into a standalone search query with local Qwen (temperature 0), using the
  last few turns. The rewrite is used for retrieval only; the answer still sees the user's words.
- `meta_answer`: questions about the questionnaire itself ("list all questions", "total points") are
  answered in code from the parsed questionnaire, because retrieval can't enumerate.
"""

from __future__ import annotations

import json
import re

from gbi_rag import config
from gbi_rag.retrieve import named_criteria

MAX_TURNS = 3  # user+assistant pairs kept as history
MAX_TURN_CHARS = 600

DEICTIC_RE = re.compile(
    r"\b(this|that|these|those|it|its|they|them|their|the same|the question|the credit|the criterion|"
    r"what about|how about|and for|also|another|other one|which one|there|"
    r"(?:have|has|had|with|without|need|needs|got) (?:one|any))\b", re.IGNORECASE)
META_RE = re.compile(
    r"\b(list|show|give me)\b.{0,20}\b(all|every)\b.{0,20}\bquestions\b|\bhow many questions\b|"
    r"\ball (?:the )?questions\b|\b(?:total|overall|maximum|max) (?:number of )?points\b|"
    r"\bpoints in total\b|\bhow many points (?:are there|in total|overall|is the (?:whole|entire))",
    re.IGNORECASE)

REWRITE_SYSTEM = """You rewrite the user's last message as ONE standalone search query for the Green Globes
NC 2021 documents. Use the conversation only to resolve what words like "this", "it", "that" or "they" refer
to. Keep question and criterion numbers exactly as written. Do not answer the question. Do not add facts.
Reply with JSON only: {"query": "..."}"""
REWRITE_SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


def trim_history(history: list[dict] | None) -> list[dict]:
    """The last MAX_TURNS user/assistant pairs, each cut to MAX_TURN_CHARS, oldest first."""
    turns = [{"role": t["role"], "content": str(t.get("content", ""))[:MAX_TURN_CHARS]}
             for t in (history or []) if t.get("role") in ("user", "assistant") and t.get("content")]
    return turns[-2 * MAX_TURNS:]


def needs_rewrite(message: str, history: list[dict] | None) -> bool:
    """Context-dependent: there is history, the message points back ("this", "it", "what about")
    and it names no question or criterion number of its own."""
    return bool(history) and bool(DEICTIC_RE.search(message)) and not named_criteria(message)


def question_text(number: str) -> str:
    """The parsed questionnaire's text for a question number, or '' (no data or unknown number)."""
    try:
        from gbi_rag import questionnaire

        item = questionnaire.load().items.get(number)
    except (OSError, ValueError):
        return ""
    return item.text if item else ""


def points_back(message: str) -> bool:
    """The message refers to something not named in it ("this question", "it") and names no number."""
    return bool(DEICTIC_RE.search(message)) and not named_criteria(message)


def valid_rewrite(message: str, query: str) -> bool:
    q = query.strip()
    return 3 <= len(q) <= max(4 * len(message), 250)


def rewrite_query(message: str, history: list[dict], focus: str | None = None) -> str:
    """Standalone search query for a follow-up; the original message if the rewrite fails a check."""
    from gbi_rag.generate import LLMNotReadyError, _chat

    convo = "\n".join(f"{t['role'].capitalize()}: {t['content']}" for t in trim_history(history))
    focus_line = f"\nThe user is working on question {focus}." if focus else ""
    user = f"Conversation:\n{convo}{focus_line}\n\nLast message: {message}"
    try:
        raw, _ = _chat(REWRITE_SYSTEM, user, schema=REWRITE_SCHEMA)
        query = str(json.loads(raw).get("query", ""))
    except (LLMNotReadyError, json.JSONDecodeError, AttributeError, TypeError):
        return message
    return query.strip() if valid_rewrite(message, query) else message


def meta_answer(message: str) -> str | None:
    """A code answer for questions about the whole questionnaire, or None."""
    if not META_RE.search(message) or named_criteria(message):
        return None
    try:
        from gbi_rag import questionnaire

        q = questionnaire.load()
    except (OSError, ValueError):
        return None
    if not q.groups:
        return None
    lines = []
    total_points = q.total_points
    questions = [i for i in q.items.values() if i.level == 3 and not i.flagged]
    lines.append(f"Green Globes NC 2021 has {len(q.groups)} credit groups and {len(questions)} questions across "
                 f"{len(q.areas())} assessment areas, {total_points:g} points in total before N/A answers.")
    for area in q.areas():
        groups = q.groups_in(area)
        area_points = sum(m for sec, (_, m) in q.sections.items() if any(g.number.startswith(sec + ".") for g in groups))
        lines.append(f"- {area}: {len(groups)} credit groups, {area_points or sum(g.points_available for g in groups):g} points")
    lines.append("To browse every question, open the Workspace page, or use its All questions table to filter "
                 "and export them. Ask here about a specific question or credit group, for example 2.2.1.5.")
    return "\n".join(lines)
