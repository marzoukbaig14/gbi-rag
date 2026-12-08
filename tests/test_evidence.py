"""Evidence pre-check: extraction, selection, quote validation and verdicts (ADR 0006). Made-up docs only."""

import io
import json

import pytest

from gbi_rag import evidence
from gbi_rag import questionnaire as qn

ITEM = qn.Item("9.1.1.1", 3, "9.1.1", "Site", "Are widgets installed on every floor?",
               options=[qn.Option("Yes", 8, 8), qn.Option("No", 0, 8)], guidance="Widgets must be blue.",
               recommended=["Widget installation log", "Floor plans"])
UPLOAD = """Widget Installation Log
Project: Example Hall

Floor 1: 12 blue widgets installed on 3 May 2024 by Acme Widgets.
Floor 2: 10 blue widgets installed on 4 May 2024.

Signed: site manager."""


def test_extract_text_types_and_limits():
    assert "Floor 1" in evidence.extract_text("log.txt", UPLOAD.encode())
    import docx
    d = docx.Document()
    d.add_paragraph("Widgets installed on floor 1.")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Floor", "Count"
    buf = io.BytesIO()
    d.save(buf)
    text = evidence.extract_text("log.docx", buf.getvalue())
    assert "floor 1" in text and "Floor | Count" in text
    with pytest.raises(evidence.EvidenceError, match="only pdf"):
        evidence.extract_text("photo.png", b"x")
    with pytest.raises(evidence.EvidenceError, match="limit"):
        evidence.extract_text("big.txt", b"x" * 2048, max_mb=0.001)
    with pytest.raises(evidence.EvidenceError, match="no extractable text"):
        evidence.extract_text("empty.md", b"   \n ")


def test_pieces_label_pages_and_parts():
    paged = "[page 1]\nIntro text.\n[page 2]\nWidgets on floor 2."
    assert evidence.pieces(paged) == [("page 1", "Intro text."), ("page 2", "Widgets on floor 2.")]
    parts = evidence.pieces("\n\n".join(["a" * 900, "b" * 900, "c" * 50]), size=1000)
    assert [label for label, _ in parts] == ["part 1", "part 2"] and parts[1][1].startswith("b")


def test_select_keeps_everything_that_fits():
    parts = [("part 1", "x" * 10), ("part 2", "y" * 10)]
    assert evidence.select(parts, ITEM, budget=100) == parts


def test_quote_validation_normalizes():
    assert evidence.quote_in("12 blue widgets installed on 3 May 2024", UPLOAD)
    assert evidence.quote_in("FLOOR 2:  10 blue widgets", UPLOAD)  # case, spacing, punctuation
    assert not evidence.quote_in("15 red widgets installed", UPLOAD)
    assert not evidence.quote_in("May", UPLOAD)  # too short to prove anything


def test_validate_turns_unsupported_quotes_into_unclear():
    reqs = evidence.requirements(ITEM)
    assert len(reqs) == 3 and reqs[0] == "Recommended document: Widget installation log"
    reply = {"about_this_question": True, "summary": "A log.", "requirements": [
        {"id": 1, "status": "found", "quote": "Widget Installation Log", "where": "part 1"},
        {"id": 2, "status": "found", "quote": "Floor plan showing all widgets", "where": "part 1"},  # invented
        {"id": 3, "status": "found", "quote": "", "where": ""},  # found without a quote
        {"id": 9, "status": "found", "quote": "x", "where": ""}]}  # unknown id
    out = evidence.validate(reply, reqs, UPLOAD)
    assert [r["status"] for r in out["requirements"]] == ["found", "unclear", "unclear"]
    assert out["failed_quotes"] == [{"requirement": reqs[1], "quote": "Floor plan showing all widgets"}]
    assert out["verdict"] == evidence.GAPS


def test_verdicts():
    assert evidence.verdict(True, ["found", "found"]) == evidence.COMPLETE
    assert evidence.verdict(True, ["found", "missing"]) == evidence.GAPS
    assert evidence.verdict(True, ["missing", "unclear"]) == evidence.GAPS  # on topic, nothing shown yet
    assert evidence.verdict(False, ["found", "found"]) == evidence.MISMATCH  # model: different topic


def test_check_retries_json_once(monkeypatch):
    calls = []
    good = {"about_this_question": True, "summary": "ok", "requirements": [
        {"id": i, "status": "found", "quote": q, "where": "part 1"} for i, q in
        [(1, "Widget Installation Log"), (2, "Floor 1: 12 blue widgets"), (3, "Floor 2: 10 blue widgets installed")]]}

    def fake(system, user, *, schema=None, on_token=None, history=None, followup=None):
        calls.append(followup)
        return ("{broken" if len(calls) == 1 else json.dumps(good)), {}

    from gbi_rag import generate
    monkeypatch.setattr(generate, "_chat", fake)
    out = evidence.check(ITEM, "log.txt", UPLOAD)
    assert out["verdict"] == evidence.COMPLETE and out["file"] == "log.txt" and out["note"] == evidence.NOTE
    assert calls[0] is None and calls[1][0]["content"] == "{broken"
    monkeypatch.setattr(generate, "_chat", lambda *a, **k: ("{broken", {}))
    assert evidence.check(ITEM, "log.txt", UPLOAD)["verdict"] == evidence.FAILED


def test_sub_question_uses_parent_context():
    from gbi_rag import questionnaire as qn

    parent = qn.Item("9.1.1.2", 3, "9.1.1", "Site", "Are widget coatings low-emitting?",
                     recommended=["Widget coating log"])
    child = qn.Item("9.1.1.2.1", 4, "9.1.1", "Site", "70% by volume comply", parent="9.1.1.2")
    reqs = evidence.requirements(child, parent)
    assert reqs[0] == "Recommended document: Widget coating log"
    prompt = evidence.build_prompt(child, reqs, [("part 1", "text")], "log.txt", parent)
    assert "Part of question 9.1.1.2: Are widget coatings low-emitting?" in prompt
