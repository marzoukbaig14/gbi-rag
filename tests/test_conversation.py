"""Follow-ups, chat history order and meta questions (ADR 0006). Synthetic data only."""

import json
from types import SimpleNamespace

from gbi_rag import conversation, generate, questionnaire


def test_chat_puts_history_before_the_question_and_followup_after(monkeypatch):
    seen = {}

    def fake_chat(**kwargs):
        seen["messages"] = kwargs["messages"]
        return SimpleNamespace(message=SimpleNamespace(content="ok"), prompt_eval_count=1, eval_count=1)

    import ollama
    monkeypatch.setattr(ollama, "chat", fake_chat)
    history = [{"role": "user", "content": "earlier q"}, {"role": "assistant", "content": "earlier a"}]
    followup = [{"role": "assistant", "content": "bad"}, {"role": "user", "content": "fix it"}]
    generate._chat("SYS", "now", history=history, followup=followup)
    assert [m["content"] for m in seen["messages"]] == ["SYS", "earlier q", "earlier a", "now", "bad", "fix it"]


def test_json_retry_keeps_history_first(monkeypatch):
    calls = []

    def fake(system, user, *, schema=None, on_token=None, history=None, followup=None):
        calls.append((history, followup))
        if len(calls) == 1:
            return "not json", {"prompt_tokens": 1, "answer_tokens": 1}
        return json.dumps({"answerable": True, "answer": "Yes [1].", "citations": [1], "caveats": []}), {
            "prompt_tokens": 1, "answer_tokens": 1}

    monkeypatch.setattr(generate, "_chat", fake)
    chunk = {"collection": "nc2021-criteria", "question": "9.1.1.1", "assessment_area": "Site", "doc_file": "m.md",
             "text": "Criterion 9.1.1 | x\n\nAward 4 points."}
    hist = [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}]
    out = generate.generate_v1("What is it?", [chunk], structured=True, history=hist)
    assert out["status"] == "answered"
    assert calls[0] == (hist, None)
    assert calls[1][0] == hist and calls[1][1][0]["content"] == "not json"


def test_needs_rewrite():
    hist = [{"role": "user", "content": "What does 2.2.1.5 ask?"}, {"role": "assistant", "content": "A rack."}]
    assert conversation.needs_rewrite("What proof does this question need?", hist)
    assert conversation.needs_rewrite("And what about the points for it?", hist)
    assert not conversation.needs_rewrite("What proof does this question need?", [])  # no history
    assert not conversation.needs_rewrite("What does 9.1.1.1 require?", hist)  # names its own number
    assert not conversation.needs_rewrite("How many points is landscaping worth?", hist)  # standalone


def test_rewrite_falls_back_to_the_message(monkeypatch):
    hist = [{"role": "user", "content": "What does 9.1.1.1 ask?"}, {"role": "assistant", "content": "Widgets."}]
    monkeypatch.setattr(generate, "_chat", lambda *a, **k: (json.dumps({"query": "proof needed for 9.1.1.1"}), {}))
    assert conversation.rewrite_query("What proof does it need?", hist) == "proof needed for 9.1.1.1"
    monkeypatch.setattr(generate, "_chat", lambda *a, **k: (json.dumps({"query": ""}), {}))
    assert conversation.rewrite_query("What proof does it need?", hist) == "What proof does it need?"
    monkeypatch.setattr(generate, "_chat", lambda *a, **k: ("not json", {}))
    assert conversation.rewrite_query("What proof does it need?", hist) == "What proof does it need?"
    monkeypatch.setattr(generate, "_chat", lambda *a, **k: (json.dumps({"query": "x" * 500}), {}))
    assert conversation.rewrite_query("And it?", hist) == "And it?"  # far longer than the message


def test_trim_history_keeps_recent_turns():
    hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}" + "x" * 900} for i in range(10)]
    out = conversation.trim_history(hist)
    assert len(out) == 6 and out[0]["content"].startswith("m4") and len(out[0]["content"]) == 600


def _tiny_questionnaire():
    q = questionnaire.Questionnaire(groups={}, items={}, sections={"9.1": ("Widgets", 10.0)})
    g = questionnaire.Group("9.1.1", "Widgets", "Site", 10.0, "m.md")
    g.items.append(questionnaire.Item("9.1.1.1", 3, "9.1.1", "Site", "Widgets?",
                                      options=[questionnaire.Option("Yes", 10, 10)]))
    q.groups["9.1.1"] = g
    q.items["9.1.1.1"] = g.items[0]
    return q


def test_meta_answer_routes_whole_questionnaire_questions(monkeypatch):
    monkeypatch.setattr(questionnaire, "load", _tiny_questionnaire)
    out = conversation.meta_answer("Can you list all the questions?")
    assert out and "1 credit groups and 1 questions" in out and "10 points" in out and "Workspace" in out
    assert conversation.meta_answer("How many points in total?")
    assert conversation.meta_answer("How many points does 9.1.1 have?") is None  # a specific group: retrieval
    assert conversation.meta_answer("What does 9.1.1.1 ask?") is None


def test_points_back_and_focus_note(monkeypatch):
    assert conversation.points_back("What proof does this question need?")
    assert not conversation.points_back("What proof does 9.1.1.1 need?")
    assert not conversation.points_back("What is a widget log?")
    seen = {}
    monkeypatch.setattr(conversation, "question_text", lambda n: "Are widgets installed?")
    monkeypatch.setattr(generate, "retrieve", lambda q, k, pipeline, focus: seen.setdefault("search", q) and [])
    out = generate.ask("What proof does this question need?", pipeline="v1", focus="9.1.1.1", about="9.1.1.1.2")
    assert seen["search"] == "What proof does this question need? (question 9.1.1.1.2: Are widgets installed?)"
    assert out["search_query"] == seen["search"] and out["status"] == "not_found"  # no chunks retrieved


def test_needs_rewrite_have_one():
    hist = [{"role": "user", "content": "What does 9.1.1.1 ask?"}, {"role": "assistant", "content": "Widget reports."}]
    assert conversation.needs_rewrite("How many products have one?", hist)
    assert not conversation.needs_rewrite("Is one widget enough for Green Globes?", hist)
