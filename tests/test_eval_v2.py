"""v2 eval helpers (ADR 0006). Synthetic data only."""

from gbi_rag import eval_v2, evidence


def test_resolved_by_query_or_retrieved_chunk():
    assert eval_v2.resolved("proof for 9.1.1.1 widgets", [], "9.1.1.1")
    assert eval_v2.resolved("proof needed", [{"question": "9.1.1.1.2"}], "9.1.1.1")  # a sub-question
    assert eval_v2.resolved("proof needed", [{"question": "9.1.1.1"}], "9.1.1.1.2")  # its parent question
    assert not eval_v2.resolved("proof needed", [{"question": "9.1.1"}], "9.1.1.1.2")  # a whole group is too broad
    assert not eval_v2.resolved("proof needed", [{"question": "9.1.2.1"}, {"doc_file": "x.md"}], "9.1.1.1")


def test_case_passes():
    assert eval_v2.case_passes("match", evidence.COMPLETE)
    assert eval_v2.case_passes("match", evidence.GAPS)
    assert not eval_v2.case_passes("match", evidence.MISMATCH)
    assert not eval_v2.case_passes("match", evidence.FAILED)
    assert eval_v2.case_passes("mismatch", evidence.MISMATCH)
    assert not eval_v2.case_passes("mismatch", evidence.GAPS)


def test_summaries():
    rows = [{"id": "F1.1", "conversation": "F1", "turn": 1, "resolved": None, "rewritten": False},
            {"id": "F1.2", "conversation": "F1", "turn": 2, "resolved": True, "rewritten": True, "on_target": True},
            {"id": "F1.3", "conversation": "F1", "turn": 3, "resolved": False, "rewritten": False}]
    grades = {("followups", "F1.2"): {"correctness": "2", "citation_ok": "yes"},
              ("followups", "F1.3"): {"correctness": "1", "citation_ok": "no"}}
    s = eval_v2.followup_summary(rows, grades)
    assert s["followup_turns"] == 2 and s["resolved"] == 0.5 and s["rewritten"] == 1 and s["on_target"] == 0.5
    assert s["right"] == 0.5 and s["right_or_partial"] == 1.0 and s["citation_ok"] == 0.5
    cases = [{"expected": "match", "passed": True, "failed_quotes": [{"quote": "q", "requirement": "r"}]},
             {"expected": "mismatch", "passed": False, "failed_quotes": []}]
    e = eval_v2.evidence_summary(cases)
    assert e["passed"] == 0.5 and e["matched_passed"] == "1/1" and e["mismatched_passed"] == "0/1"
    assert e["failed_quotes"] == 1
