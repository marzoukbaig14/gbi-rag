"""Demo project builder on the invented credit group from test_questionnaire (ADR 0006)."""

import json

from gbi_rag import demo, present
from gbi_rag import questionnaire as qn
from tests.test_questionnaire import DOC


def _q():
    g = qn.parse_doc(DOC, "9.1.1_Site_Widgets.md")
    q = qn.Questionnaire({g.number: g}, {i.number: i for i in g.items})
    qn._link_choices(q)
    return q


def test_attach_target_and_resolve():
    q = _q()
    g = q.groups["9.1.1"]
    assert demo.attach_target(q, g, "9.1.1.1_Site_Widget-Log.md") == "9.1.1.1"
    assert demo.attach_target(q, g, "9.1.1.2_Site_Practices.md") == "9.1.1.2.1"  # container -> first scored child
    assert demo.attach_target(q, g, "9.1.1_Site_Overview.md") == "9.1.1.2.1"  # group doc -> first unconditional
    assert demo.resolve(q, "9.1.1", "Path A: Widgets") == "Path A: Widgets"
    assert demo.resolve(q, "9.1.1.1", "Maybe") is None


def test_build_project_prefills_only_matching_answers(tmp_path, monkeypatch):
    q = _q()
    prefill = tmp_path / "prefill.json"
    prefill.write_text(json.dumps({"name": "Example Hall (demo)", "answers": {
        "9.1.1": {"answer": "Path A: Widgets", "why": "Deck says Path A."},
        "9.1.1.1": {"answer": "Sometimes", "why": "not an option"}}}))
    (tmp_path / "sorted").mkdir()
    (tmp_path / "sorted" / "log.md").write_text("---\ntitle: x\n---\nWidgets.")
    catalog = tmp_path / "catalog.csv"
    catalog.write_text("file_name,sorted_path,is_canonical\n9.1.1.1_Site_Widget-Log.md,log.md,True\n")
    monkeypatch.setattr(demo, "PREFILL", prefill)
    monkeypatch.setattr(demo, "REPORT", tmp_path / "report.md")
    monkeypatch.setattr(demo.config, "CATALOG_PATH", catalog)
    monkeypatch.setattr(demo.config, "SORTED_DIR", tmp_path / "sorted")
    present.catalog_paths.cache_clear()
    try:
        p = demo.build_project(q)
    finally:
        present.catalog_paths.cache_clear()
    assert p.demo and p.name == "Example Hall (demo)"
    assert p.answers == {"9.1.1": "Path A: Widgets"}  # the non-matching answer is skipped
    assert p.evidence["9.1.1.1"] == [{"file": "9.1.1.1_Site_Widget-Log.md", "source": "demo",
                                      "sorted_path": "log.md", "verdict": ""}]
    report = (tmp_path / "report.md").read_text()
    assert "9.1.1** = Path A: Widgets" in report and "skipped" in report
