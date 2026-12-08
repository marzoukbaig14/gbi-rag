"""Questionnaire parsing, visibility and score math on an invented credit group (ADR 0006)."""

import pytest

from gbi_rag import questionnaire as qn
from gbi_rag import workspace

# Invented: group 9.1.1 "Widgets" (20 points). Path A or B (B can earn 4 fewer points), a container
# question with two scored sub-questions, an N/A option, a wrapped condition, a Score Points table.
DOC = '''---
title: "Green Globes NC 2021 criteria 9.1.1: Widgets"
green_globes_criterion: "9.1.1"
assessment_area: "Site"
points_available: "20"
---
# 9.1.1 Widgets

## Questions in this credit group
- **9.1.1.1:** Are widgets installed?

## Wake Tech project examples
Converted Wake Tech documents for this credit group:
- `9.1.1.1_Site_Widget-Log.md`: Widget log

## Criteria text and assessment guidance
• Path A: Widgets
• Path B: Gadgets

Scoring: Path A: Widgets = 0 (max 0); Path B: Gadgets = 0 (max 4)

Criterion only visible if 9.1.1 is answered with "Path A:
Widgets"

### 9.1.1.1 (ANSI #1.1.1.1)

Are widgets installed?

• Yes (8 points)

• No (0 points)

• N/A

**Assessment Guidance**

Widgets must be blue.
Recommended Documents
• Widget log
• Site plan

Scoring: Yes = 8 (max 8); No = 0 (max 8); N/A = 0 (max 0)

### 9.1.1.2 (ANSI #1.1.1.2)

Are the following widget practices in place?

#### 9.1.1.2.1 (ANSI #1.1.1.2.1)

Widgets are labelled.

Scoring: Yes = 6 (max 6); No = 0 (max 6)

#### 9.1.1.2.2 (ANSI #1.1.1.2.2)

Widgets are counted.

Scoring: Score Points | All widgets | 6 | 6 | Half the widgets | 3 | 6 | None | 0 | 6

Criterion only visible if 9.1.1 is answered with "Path B: Gadgets"

### 9.1.1.3 (ANSI #1.1.1.3)

Are gadgets installed?

Scoring: Yes = 12 (max 12); No = 0 (max 12)
'''


@pytest.fixture
def q():
    g = qn.parse_doc(DOC, "9.1.1_Site_Widgets.md")
    quest = qn.Questionnaire({g.number: g}, {i.number: i for i in g.items}, {"9.1": ("Widgets", 18.0)})
    qn._link_choices(quest)
    return quest


def test_parse_items_options_and_conditions(q):
    g = q.groups["9.1.1"]
    assert [o.label for o in g.selector] == ["Path A: Widgets", "Path B: Gadgets"]
    i1 = q.items["9.1.1.1"]
    assert i1.text == "Are widgets installed?" and i1.recommended == ["Widget log", "Site plan"]
    assert [(o.label, o.points, o.max) for o in i1.options] == [("Yes", 8, 8), ("No", 0, 8), ("N/A", 0, 0)]
    assert i1.condition == ("9.1.1", "Path A: Widgets")  # wrapped condition line joined
    assert "blue" in i1.guidance
    assert q.items["9.1.1.2"].is_container and not q.items["9.1.1.2"].scored
    assert q.items["9.1.1.2.1"].parent == "9.1.1.2"
    assert [o.label for o in q.items["9.1.1.2.2"].options] == ["All widgets", "Half the widgets", "None"]
    assert g.linked_docs == ["9.1.1.1_Site_Widget-Log.md"]


def test_visibility_follows_path_and_parent(q):
    assert not qn.visible(q, q.items["9.1.1.1"], {})  # path not chosen yet
    a = {"9.1.1": "Path A: Widgets"}
    assert qn.visible(q, q.items["9.1.1.1"], a) and not qn.visible(q, q.items["9.1.1.3"], a)
    assert qn.visible(q, q.items["9.1.1.2.1"], a)  # unconditional sub-question
    b = {"9.1.1": "Path B: Gadgets"}
    assert qn.visible(q, q.items["9.1.1.3"], b) and not qn.visible(q, q.items["9.1.1.1"], b)


def test_match_option_tolerates_cut_and_dashes():
    opts = [qn.Option("Path A: Performance - Widget Standard 90.1-2010, Appendix G", 0, 0),
            qn.Option("Path B: Performance - Gadget Emissions", 0, 0)]
    assert qn.match_option("Path A: Performance Widget Standard 90.1-2010", opts) is opts[0]  # dash missing
    assert qn.match_option("Path B: Performance - Gadget", opts) is opts[1]  # cut at a line break
    assert qn.match_option("Path Z: Nothing", opts) is None


def test_score_math(q):
    g = q.groups["9.1.1"]
    open_ = qn.score_group(q, g, {})
    assert (open_.earned, open_.applicable) == (0, 20)  # path open: the whole header total stays applicable
    a = {"9.1.1": "Path A: Widgets", "9.1.1.1": "Yes", "9.1.1.2.1": "Yes"}
    s = qn.score_group(q, g, a)
    assert (s.earned, s.applicable) == (14, 20)  # 8 + 6 earned; 8 + 6 + 6 applicable (one unanswered)
    assert s.answered == 2 and s.visible == 3 and s.answered_applicable == 14
    na = qn.score_group(q, g, {**a, "9.1.1.1": "N/A"})
    assert (na.earned, na.applicable) == (6, 12)  # N/A takes its 8 out of the denominator
    b = qn.score_group(q, g, {"9.1.1": "Path B: Gadgets", "9.1.1.3": "Yes", "9.1.1.2.1": "Yes",
                              "9.1.1.2.2": "All widgets"})
    assert (b.earned, b.applicable) == (20, 20)  # 12 + 6 + 6 = 24 earned, capped at the 20-point header; +4 path max


def test_section_cap_and_rating(q):
    a = {"9.1.1": "Path B: Gadgets", "9.1.1.3": "Yes", "9.1.1.2.1": "Yes", "9.1.1.2.2": "All widgets"}
    total = qn.score(q, a)["total"]
    assert (total.earned, total.applicable) == (18, 18)  # section 9.1 caps at 18
    assert qn.rating(84.9) == "Three Green Globes" and qn.rating(85) == "Four Green Globes"
    assert qn.rating(55) == "Two Green Globes" and qn.rating(35) == "One Green Globes"
    assert qn.rating(34.9) == qn.NOT_CERTIFIED


def test_typed_in_points_are_capped(q):
    item = qn.Item("9.9.9.9", 3, "9.9.9", "Site", "Typed", manual_max=5)
    assert qn.picked_option(item, "7").points == 5 and qn.picked_option(item, "x") is None


def test_project_roundtrip_and_exports(q, tmp_path):
    p = workspace.Project("Test Building", answers={"9.1.1": "Path A: Widgets", "9.1.1.1": "N/A"})
    p.evidence["9.1.1.2.1"] = [{"file": "log.pdf", "verdict": "has gaps"}]
    workspace.save(p, tmp_path)
    assert workspace.list_projects(tmp_path) == [("test-building", "Test Building")]
    back = workspace.load("test-building", tmp_path)
    assert back.answers == p.answers and back.evidence == p.evidence
    rows = workspace.rows(q, back)
    assert {r["number"]: r["status"] for r in rows} == {"9.1.1.1": "N/A", "9.1.1.2.1": "unanswered",
                                                        "9.1.1.2.2": "unanswered"}
    assert next(r for r in rows if r["number"] == "9.1.1.2.1")["evidence"] == "has gaps"
    assert workspace.export_csv(q, back).splitlines()[0].startswith("number,area,credit group,question")
    md = workspace.export_markdown(q, back)
    assert "# Test Building" in md and workspace.SCORE_NOTE in md and "9.1.1: Path A: Widgets" in md
    workspace.delete("test-building", tmp_path)
    assert workspace.list_projects(tmp_path) == []


def test_area_progress_counts_path_choices(q):
    p = workspace.Project("x", answers={"9.1.1": "Path A: Widgets", "9.1.1.1": "Yes"})
    prog = workspace.area_progress(q, p)["Site"]
    assert prog == {"visible": 4, "answered": 2, "evidence": {}}  # 3 questions + the path choice
