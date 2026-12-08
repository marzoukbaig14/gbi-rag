"""Tests for the v1 pipeline: chunking, labels and citations, boosts, eval metrics.

All docs here are synthetic; no source document text.
"""

from gbi_rag import config
from gbi_rag.eval import metrics, percentile, score_retrieval
from gbi_rag.generate import (
    REFUSAL,
    build_prompt_v1,
    caveats_for,
    cited_labels,
    fit_to_context,
    label,
    render_citations,
)
from gbi_rag.ingest import chunk_naive, chunk_v1, doc_caveat, pack
from gbi_rag.retrieve import (
    BOOST_AREA,
    BOOST_EXACT,
    BOOST_FOCUS,
    BOOST_FOCUS_GROUP,
    BOOST_RELATED,
    boost,
    group_of,
    named_areas,
    named_criteria,
)

CRITERIA_HEADER = {
    "title": "Criterion 9.1.1: Widgets",
    "green_globes_criterion": "9.1.1",
    "assessment_area": "Materials",
    "document_category": "Criteria-Manual",
    "document_date": "2021-01-01",
    "source_files": ["Manual.pdf"],
    "source_pages": "10-12",
}
CRITERIA_BODY = """## Questions

- **9.1.1.1:** Are widgets used?
- **9.1.1.2A:** Are widgets blue?

## Intro

The group is worth 7 points.

### 9.1.1.1 Widgets used

Guidance text. Scoring: max 4 points.

### 9.1.1.2A Blue widgets

Award (3 points) if blue.
"""

EVIDENCE_HEADER = {
    "title": "Widget Log",
    "green_globes_criterion": "9.1.1",
    "assessment_area": "Materials",
    "document_category": "Project-Evidence",
    "document_date": "2023-05-01",
    "source_files": ["Widget Log.pdf"],
    "extraction": "transcribed from image",
}
TABLE = "\n".join(["| item | count |", "|---|---|"] + [f"| widget {i} | {i} |" for i in range(40)])
EVIDENCE_BODY = f"""## Summary

<!-- page 1 -->
First page text.

<!-- page 2 -->
{TABLE}
"""


def criteria_doc():
    return {"doc_file": "crit.md", "header": CRITERIA_HEADER, "body": CRITERIA_BODY, "raw": CRITERIA_BODY}


def evidence_doc():
    return {"doc_file": "log.md", "header": EVIDENCE_HEADER, "body": EVIDENCE_BODY, "raw": EVIDENCE_BODY}


# --- ingest ---


def test_criteria_doc_gives_one_chunk_per_question_with_metadata():
    chunks = chunk_v1(criteria_doc())
    by_q = {c["question"]: c for c in chunks if c["question"]}
    assert set(by_q) == {"9.1.1.1", "9.1.1.2A"}
    assert by_q["9.1.1.1"]["question_text"] == "Are widgets used?"
    assert by_q["9.1.1.1"]["question_points"] == "4"
    assert by_q["9.1.1.2A"]["question_points"] == "3"
    assert all(c["collection"] == "nc2021-criteria" and c["program"] == "NC" for c in chunks)
    assert all(c["text"].startswith("Criterion 9.1.1: Widgets | Criterion 9.1.1 (Materials) |") for c in chunks)
    # the text before the first ### becomes one chunk per ## section
    assert {c["section"] for c in chunks if not c["question"]} == {"Questions", "Intro"}


def test_evidence_doc_splits_on_page_markers_and_keeps_pages():
    chunks = chunk_v1(evidence_doc())
    assert [c["page"] for c in chunks] == [1, 2]
    assert chunks[0]["collection"] == "wake-tech-evidence"
    assert chunks[0]["source_file"] == "Widget Log.pdf"
    assert all("transcribed" in c["caveat"] for c in chunks)


def test_heading_only_piece_is_dropped():
    assert not any(c["text"].rstrip().endswith("## Summary") for c in chunk_v1(evidence_doc()))


def test_table_is_never_split_even_when_over_the_limit():
    assert len(TABLE) > 500
    pieces = pack("Intro line.\n\n" + TABLE + "\n\nAfter.", limit=500)
    assert TABLE in pieces
    chunks = chunk_v1(evidence_doc(), limit=500)
    assert sum(TABLE in c["text"] for c in chunks) == 1


def test_pack_respects_limit_for_prose():
    text = "\n\n".join("word " * 50 for _ in range(10))
    assert all(len(p) <= 300 for p in pack(text, limit=300))


def test_doc_caveat_from_notes():
    assert "expir" in doc_caveat({"notes": "Certificate expired in 2022."}).lower()
    assert doc_caveat({"notes": "Clean scan."}) == ""


def test_naive_chunks_keep_last_page_marker():
    doc = evidence_doc()
    chunks = chunk_naive(doc, size=60, overlap=10)
    assert chunks[0]["id"] == "log.md#n0" and chunks[0]["caveat"] == ""
    assert chunks[0]["page"] == ""  # window starts before any marker
    assert chunks[-1]["page"] == 2


# --- labels, prompt, citations ---


def test_label_forms():
    assert label({"source_file": "a.pdf", "page": 3}) == "[a.pdf p.3]"
    assert label({"source_file": "m.pdf", "page": "", "source_pages": "10-12", "question": "9.1.1.1"}) == \
        "[m.pdf pp.10-12 §9.1.1.1]"
    assert label({"source": "old.pdf"}) == "[old.pdf]"


def test_cited_labels_parses_v1_forms():
    answer = "A [m.pdf pp.10-12 §9.1.1.1]. B [Source: a.pdf p.3-4]. C [a.pdf p.1-100]."
    assert cited_labels(answer) == ["[m.pdf pp.10-12 §9.1.1.1]", "[a.pdf p.3]", "[a.pdf p.4]", "[a.pdf p.1]",
                                    "[a.pdf p.100]"]


def test_render_citations_replaces_source_numbers():
    chunks = [{"source_file": "a.pdf", "page": 1}, {"source_file": "b.pdf", "page": 2}]
    out = render_citations("X [S1]. Y [S1, S2]. Z [S9].", chunks)
    assert out == "X [a.pdf p.1]. Y [a.pdf p.1] [b.pdf p.2]. Z [S9]."


def test_build_prompt_v1_shows_date_origin_and_caveat():
    chunks = chunk_v1(evidence_doc())
    prompt = build_prompt_v1("How many widgets?", chunks)
    assert "[S1] [Widget Log.pdf p.1]" in prompt and "[S2] [Widget Log.pdf p.2]" in prompt
    assert "Date: 2023-05-01 | From: Wake Tech project evidence" in prompt
    assert "CAVEAT:" in prompt
    assert prompt.rstrip().endswith('add a sentence starting with "Caveat:".')


def test_caveats_for_only_cited_chunks_and_not_refusals():
    chunks = [{"source_file": "a.pdf", "page": 1, "caveat": "old"}, {"source_file": "b.pdf", "page": 1, "caveat": "x"}]
    assert caveats_for("Yes [a.pdf p.1].", chunks) == ["old"]
    assert caveats_for(REFUSAL, chunks) == []


def test_fit_to_context_drops_lowest_ranked_chunks(monkeypatch):
    monkeypatch.setattr(config, "LLM_NUM_CTX", 1300)
    monkeypatch.setattr(config, "ANSWER_RESERVE", 1000)  # budget: 300 tokens = ~900 chars
    chunks = [{"source_file": f"{i}.pdf", "page": 1, "text": "x" * 100} for i in range(5)]
    kept = fit_to_context("sys", "q?", chunks, build_prompt_v1)
    assert 0 < len(kept) < 5
    assert kept == chunks[: len(kept)]


# --- retrieve boosts ---


def test_named_criteria_and_group():
    assert named_criteria("What about 2.2.1.5 and 1.3.1A.1 vs 2.2.1.5?") == ["2.2.1.5", "1.3.1A.1"]
    assert named_criteria("Version 12.2.1.5 or 0.5") == []
    assert group_of("1.3.1A.1") == "1.3.1"
    assert group_of("6.2.1") == "6.2.1"


def test_named_areas_uses_routing_terms():
    assert named_areas("Which EPDs were submitted?") == {"Materials"}
    assert "Indoor Environment" in named_areas("VOC limits for paint")


def test_boost_weights():
    q = {"question": "2.2.1.5", "criterion": "2.2.1", "assessment_area": "Site"}
    other = {"question": "2.2.1.2", "criterion": "2.2.1", "assessment_area": "Site"}
    far = {"question": "", "criterion": "5.1.1", "assessment_area": "Materials"}
    assert boost(q, ["2.2.1.5"], set()) == BOOST_EXACT
    assert boost(other, ["2.2.1.5"], set()) == BOOST_RELATED
    assert boost(far, ["2.2.1.5"], set()) == 0
    assert boost(q, ["2.2.1.5"], {"Site"}) == round(BOOST_EXACT + BOOST_AREA, 4)
    assert boost(q, [], set(), focus="2.2.1.5") == BOOST_FOCUS
    assert boost(other, [], set(), focus="2.2.1.5") == BOOST_FOCUS_GROUP


# --- eval ---


def test_percentile_nearest_rank():
    values = list(range(1, 21))
    assert percentile(values, 90) == 18
    assert percentile(values, 50) == 10
    assert percentile([5.0], 90) == 5.0


def test_score_retrieval():
    item = {"expected_docs": ["a.md", "b.md"], "required_docs": ["a.md", "c.md"]}
    got = score_retrieval(item, [{"doc_file": "x.md"}, {"doc_file": "b.md"}, {"doc_file": "a.md"}])
    assert got == {"hit": True, "all_required": False, "first_hit_rank": 2}
    assert score_retrieval({"expected_docs": [], "required_docs": []}, [])["hit"] is None


def test_metrics():
    rows = [
        {"answerable": True, "hit": True, "all_required": True, "latency_s": 1.0, "prompt_tokens": 100,
         "refused": False, "cited_unknown": []},
        {"answerable": True, "hit": False, "all_required": False, "latency_s": 3.0, "prompt_tokens": 300,
         "refused": True, "cited_unknown": ["[z.pdf]"]},
        {"answerable": False, "hit": None, "all_required": None, "latency_s": 2.0, "prompt_tokens": 200,
         "refused": True, "cited_unknown": []},
    ]
    m = metrics(rows)
    assert m["hit_at_5"] == 0.5 and m["latency_median_s"] == 2.0 and m["prompt_tokens_max"] == 300
    assert m["refused_answerable"] == 1 and m["refused_out_of_scope"] == 1
    assert m["answers_with_unknown_citation"] == 1
