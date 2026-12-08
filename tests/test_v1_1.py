"""Tests for ADR 0005: hybrid retrieval pieces, answer validation, display helpers. Synthetic data only."""

import json

from gbi_rag import config
from gbi_rag.generate import (
    NO_PROJECT_EVIDENCE,
    NOT_FOUND,
    UNSUPPORTED,
    answer_words,
    finalize,
    group_sources,
    has_project_evidence,
    marker_numbers,
    needs_project_evidence,
    parse_json_reply,
    parse_plain_reply,
    system_prompt_v1,
)
from gbi_rag.ingest import linked_project_docs
from gbi_rag.present import display_label, project_examples, snippet
from gbi_rag.retrieve import BM25, cap_per_doc, named_path, other_path, path_of, rrf, tokenize

MANUAL = {"collection": "nc2021-criteria", "question": "9.1.1.1", "criterion": "9.1.1", "assessment_area": "Site",
          "doc_file": "m.md", "text": "Criterion 9.1.1 | x\n\nAward 4 points for widgets.", "caveat": ""}
EVIDENCE = {"collection": "wake-tech-evidence", "title": "Widget Log", "document_date": "2023-05-01", "page": 2,
            "doc_file": "log.md", "text": "Widget Log | x\n\nWidgets W1 and W2 installed.", "caveat": "Transcribed.",
            "cosine": 0.7}


def reply(answer, answerable=True, citations=(), caveats=()):
    return {"answerable": answerable, "answer": answer, "citations": list(citations), "caveats": list(caveats)}


# --- retrieval ---


def test_tokenize_keeps_dotted_numbers():
    assert tokenize("Is 6.2.1 worth 17 points?") == ["is", "6.2.1", "worth", "17", "points"]


def test_bm25_ranks_exact_strings_first():
    bm25 = BM25(["group 6.2.1 total 17 points", "group 6.2.2 total 9 points", "unrelated text about lighting"])
    assert bm25.top("6.2.1 17 points", 3)[0] == 0
    assert bm25.top("nothing matches zzz", 3) == []


def test_rrf_is_scaled_to_one_at_rank_one_everywhere():
    assert rrf([1, 1], 60) == 1.0
    assert rrf([1, None], 60) == 0.5
    assert rrf([1, 10], 60) > rrf([10, 10], 60)


def test_cap_per_doc_limits_then_relaxes():
    chunks = [{"doc_file": "a"}] * 4 + [{"doc_file": "b"}]
    assert [c["doc_file"] for c in cap_per_doc(chunks, 4, 3)] == ["a", "a", "a", "b"]
    assert len(cap_per_doc([{"doc_file": "a"}] * 6, 5, 3)) == 5  # too few docs: cap relaxed


def test_cap_per_doc_never_drops_the_named_question():
    chunks = [{"doc_file": "a", "question": ""}] * 3 + [{"doc_file": "a", "question": "9.1.1.1"}, {"doc_file": "b"}]
    out = cap_per_doc(chunks, 5, 3, pinned={"9.1.1.1"})
    assert [c.get("question") for c in out] == ["", "", "", "9.1.1.1", None]
    assert "9.1.1.1" not in [c.get("question") for c in cap_per_doc(chunks, 4, 3)]  # without pinning it's capped
    low = [{"doc_file": "a", "question": ""}] * 5 + [{"doc_file": "a", "question": "9.1.1.1"}]
    assert [c.get("question") for c in cap_per_doc(low, 3, 3, pinned={"9.1.1.1"})] == ["", "", "9.1.1.1"]  # ranked 6th


def test_path_filter():
    assert path_of("3.1.1B.1") == "B" and path_of("3.1.1.1") == ""
    assert other_path({"question": "3.1.1C.1.5"}, "3.1.1B.1")
    assert not other_path({"question": "3.1.1B.1"}, "3.1.1B.1")
    assert not other_path({"question": ""}, "3.1.1B.1")  # intro chunks belong to every path
    assert not other_path({"question": "3.2.1C.1"}, "3.1.1B.1")  # different group
    assert named_path("What does Path B of 3.1.1 need?", ["3.1.1"]) == "3.1.1B"
    assert named_path("What does 3.1.1 need?", ["3.1.1"]) is None


# --- answer parsing and validation ---


def test_marker_numbers():
    assert marker_numbers("2") == [2]
    assert marker_numbers("1, 3") == [1, 3]
    assert marker_numbers("1-3") == [1, 2, 3]


def test_parse_json_reply():
    good = json.dumps({"answerable": True, "answer": "Yes [1].", "citations": [1], "caveats": []})
    assert parse_json_reply(good)["answer"] == "Yes [1]."
    assert parse_json_reply("not json") is None
    assert parse_json_reply(json.dumps({"answer": "x"})) is None  # missing answerable


def test_parse_plain_reply_pulls_out_caveats_and_detects_refusal():
    r = parse_plain_reply("Two widgets [2]. Caveat: values were transcribed [2].")
    assert r["answer"] == "Two widgets [2]." and r["caveats"] == [{"text": "values were transcribed.", "source": 2}]
    assert parse_plain_reply("The sources don't answer this. They cover lighting.")["answerable"] is False


def test_plain_reply_caveat_sentence_does_not_end_inside_a_number():
    r = parse_plain_reply("Per Section 1.3.8 [2], the team must act [2]. Caveat: values were transcribed [2].")
    assert r["answer"] == "Per Section 1.3.8 [2], the team must act [2]."
    whole = parse_plain_reply("Caveat: per Section 1.3.8 [2], the team must act [2].")
    assert whole["answer"] == "per Section 1.3.8 [2], the team must act [2]." and whole["caveats"] == []


def test_marker_variants_from_small_models():
    out = finalize(reply("Validity ended in 2020 [1, CAVEAT]. See [Source 2]."), [EVIDENCE, MANUAL])
    assert out["status"] == "answered" and out["answer"] == "Validity ended in 2020 [1]. See [2]."
    assert finalize(reply("A 2019 edition [sic] exists [1]."), [MANUAL])["answer"] == "A 2019 edition [sic] exists [1]."


def test_finalize_renumbers_dedupes_and_drops_unknown_citations():
    used = [MANUAL, EVIDENCE]
    out = finalize(reply("W1 and W2 are installed [2] [2] [7]. The question awards 4 points [1][2]."), used)
    assert out["status"] == "answered"
    assert out["answer"] == "W1 and W2 are installed [1]. The question awards 4 points [2] [1]."
    assert out["cited"] == [EVIDENCE, MANUAL]


def test_finalize_not_answerable_and_unsupported():
    assert finalize(reply("No.", answerable=False), [MANUAL])["answer"].startswith(NOT_FOUND)
    out = finalize(reply("Something [9]."), [MANUAL])
    assert out["status"] == "unsupported" and out["answer"].startswith(UNSUPPORTED)


def test_finalize_keeps_only_caveats_backed_by_metadata():
    used = [MANUAL, EVIDENCE]
    out = finalize(reply("Installed [2].", caveats=[{"text": "Invented.", "source": 1},
                                                    {"text": "Transcribed values.", "source": 2}]), used)
    assert [c["text"] for c in out["model_caveats"]] == ["Transcribed values."]
    assert out["answer"].endswith("Caveat: Transcribed values. [1]")


def test_finalize_shows_a_repeated_caveat_once():
    used = [EVIDENCE, {**EVIDENCE, "title": "Other Log"}]
    out = finalize(reply("Installed [1][2].", caveats=[{"text": "Expired.", "source": 1},
                                                       {"text": "Expired.", "source": 2}]), used)
    assert out["answer"].count("Caveat:") == 1


def test_finalize_project_question_needs_project_evidence():
    out = finalize(reply("The project did X [1]."), [MANUAL, EVIDENCE], project_question=True)
    assert out["status"] == "not_found" and NO_PROJECT_EVIDENCE in out["answer"]
    assert finalize(reply("W1 [2]."), [MANUAL, EVIDENCE], project_question=True)["status"] == "answered"


def test_project_evidence_checks(monkeypatch):
    assert needs_project_evidence("What did Wake Tech install?")
    assert needs_project_evidence("Which paints did the project use?")
    assert not needs_project_evidence("What does 2.2.1.5 ask?")
    monkeypatch.setattr(config, "EVIDENCE_MIN_COSINE", 0.6)
    assert has_project_evidence([MANUAL, EVIDENCE])
    assert not has_project_evidence([MANUAL, {**EVIDENCE, "cosine": 0.5}])


def test_group_sources_merges_same_label():
    a = {**EVIDENCE, "text": "Widget Log | x\n\nfirst"}
    b = {**EVIDENCE, "text": "Widget Log | x\n\nsecond"}
    groups = group_sources([a, MANUAL, b])
    assert len(groups) == 2 and len(groups[0]["chunks"]) == 2
    assert "first" in groups[0]["text"] and "second" in groups[0]["text"]


def test_answer_words_ignores_markers():
    assert answer_words("Two widgets [1][2]. Caveat: none [3].") == 4


def test_system_prompt_modes():
    assert "Reply with JSON only" in system_prompt_v1(True)
    assert "Reply in plain text" in system_prompt_v1(False) and "JSON only" not in system_prompt_v1(False)


# --- display ---


def test_display_labels():
    assert display_label(MANUAL) == "NC 2021 Manual · 9.1.1.1 · Site"
    assert display_label({**MANUAL, "question": ""}) == "NC 2021 Manual · 9.1.1 · Site"
    assert display_label(EVIDENCE) == "Widget Log · 2023-05-01 · p.2"


def test_snippet_picks_lines_matching_answer():
    chunk = {"text": "T | x\n\nline about lighting\nline about irrigation\nrain sensors on C1\nmore\nother"}
    assert snippet(chunk, "C1 has rain sensors", lines=1) == "rain sensors on C1"


def test_linked_project_docs_and_examples(tmp_path, monkeypatch):
    body = ("## Wake Tech project examples\nConverted Wake Tech documents for this credit group:\n"
            "- `9.1.1.1_Site_Widget-Log.md`: Widget log\n- `9.1.1.2_Site_Other.md`: Other\n\n"
            "Files in the Wake Tech package for this group, not converted yet:\n- 9.1.1.3 Scan.pdf\n\n## Criteria\n")
    converted, missing = linked_project_docs(body)
    assert converted == ["9.1.1.1_Site_Widget-Log.md", "9.1.1.2_Site_Other.md"] and missing == ["9.1.1.3 Scan.pdf"]
    (tmp_path / "nc").mkdir()
    (tmp_path / "nc" / "w.md").write_text("x")
    catalog = tmp_path / "catalog.csv"
    catalog.write_text("file_name,sorted_path,is_canonical\n9.1.1.2_Site_Other.md,nc/w.md,True\n")
    monkeypatch.setattr(config, "CATALOG_PATH", catalog)
    monkeypatch.setattr(config, "SORTED_DIR", tmp_path)
    from gbi_rag import present
    present.catalog_paths.cache_clear()
    ex = project_examples({"linked_docs": "; ".join(converted), "linked_missing": "; ".join(missing)}, "9.1.1.2")
    present.catalog_paths.cache_clear()
    assert [d for d, _ in ex["available"]] == ["9.1.1.2_Site_Other.md"]
    assert ex["missing"] == ["9.1.1.3 Scan.pdf", "9.1.1.1_Site_Widget-Log.md"]


def test_sub_question_pins_its_parent_chunk():
    from gbi_rag.retrieve import pins, question_ancestors

    assert question_ancestors("9.1.1.1.2") == ["9.1.1.1"]
    assert question_ancestors("9.1.1.1") == []
    assert pins(["9.1.1.1.2"], {"9.1.1.1", "9.1.1"}) == {"9.1.1.1.2", "9.1.1.1"}  # no own chunk: parent kept
    assert pins(["9.1.1.1.2"], {"9.1.1.1.2", "9.1.1.1"}) == {"9.1.1.1.2"}  # own chunk: only it
    assert pins(["9.1.1"], {"9.1.1.1"}) == {"9.1.1"}
