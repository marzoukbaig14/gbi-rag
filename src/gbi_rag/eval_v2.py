"""v2 evals (ADR 0006): follow-up conversations and the evidence pre-check.

    uv run python -m gbi_rag.eval followups   # data/eval/followups.jsonl -> runs/followups-<timestamp>/
    uv run python -m gbi_rag.eval evidence    # data/eval/evidence_cases.jsonl -> runs/evidence-<timestamp>/

Both files are written by us, not taken from the GBI test set, and stay in data/eval/ (they name NDA docs).

- followups.jsonl: one conversation per line, {"id", "turns": [{"question", "target"}]}. `target` is the
  criterion the turn is about. A follow-up turn's context is "resolved" when the target is in the search
  query or one of the retrieved chunks is that criterion (or under it). Answers are graded like the main
  eval, into grades.csv with config "followups" and ids like "F1.2".
- evidence_cases.jsonl: {"id", "question", "doc", "expected": "match" | "mismatch"}. The doc is a Wake Tech
  file from data/sorted/, read as an upload. A case passes when the overall verdict is right: a match is
  "looks complete" or "has gaps", a mismatch is "doesn't match this question".

The scoring math is checked by unit tests on an invented project (tests/test_questionnaire.py).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from gbi_rag import config, evidence
from gbi_rag import questionnaire as qn

FOLLOWUPS = config.EVAL_DIR / "followups.jsonl"
EVIDENCE_CASES = config.EVAL_DIR / "evidence_cases.jsonl"
RUNS = config.EVAL_DIR / "runs"


def _load(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (see the docstring of gbi_rag.eval_v2 for its format).")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _out_dir(kind: str) -> Path:
    out = RUNS / f"{kind}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    return out


def _about(chunk: dict, target: str) -> bool:
    q = chunk.get("question") or chunk.get("criterion") or ""
    return bool(q) and (q == target or q.startswith(target + ".") or target.startswith(q + ".") and q.count(".") >= 3)


def resolved(search_query: str, retrieved: list[dict], target: str) -> bool:
    return target in search_query or any(_about(c, target) for c in retrieved)


# --- follow-ups ---


def run_followups(path: Path = FOLLOWUPS) -> Path:
    from gbi_rag.eval import WARMUP
    from gbi_rag.generate import ask
    from gbi_rag.present import display_label

    convs = _load(path)
    out = _out_dir("followups")
    ask(WARMUP, pipeline="v1")
    rows = []
    for conv in convs:
        history: list[dict] = []
        for t, turn in enumerate(conv["turns"], 1):
            r = ask(turn["question"], pipeline="v1", history=history)
            target = turn.get("target", "")
            row = {
                "id": f"{conv['id']}.{t}", "conversation": conv["id"], "turn": t, "question": turn["question"],
                "target": target, "search_query": r.get("search_query", turn["question"]),
                "rewritten": r.get("search_query", turn["question"]) != turn["question"],
                "resolved": resolved(r.get("search_query", ""), r["retrieved"], target) if target else None,
                "on_target": any(_about(c, target) for c in r["retrieved"]) if target else None,
                "answer": r["answer"], "status": r["status"], "mode": r["mode"], "latency_s": r["latency_s"],
                "cited_sources": [display_label(c) for c in r["sources"]],
                "retrieved": [{"rank": i, "id": c["id"], "label": display_label(c), "question": c.get("question"),
                               "criterion": c.get("criterion"),
                               "text": c["text"]} for i, c in enumerate(r["retrieved"], 1)],
            }
            rows.append(row)
            print(f"{row['id']:5} resolved={row['resolved']!s:5} {row['status']:9} {row['latency_s']:5.1f}s "
                  f"query: {row['search_query'][:90]}", flush=True)
            history += [{"role": "user", "content": turn["question"]}, {"role": "assistant", "content": r["answer"]}]
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    md = ["# Follow-up conversations", ""]
    for r in rows:
        md += [f"## {r['id']} (target {r['target']}, resolved {r['resolved']})", "", f"**Q:** {r['question']}", "",
               f"**Search query:** {r['search_query']}", "", f"**A ({r['status']}):** {r['answer']}", "",
               "**Cited:** " + "; ".join(r["cited_sources"]), "", "**Retrieved:**", ""]
        md += [f"- {c['rank']}. {c['label']}" for c in r["retrieved"]]
        md.append("")
    (out / "answers.md").write_text("\n".join(md))
    print(f"Saved to {out}")
    return out


# --- evidence ---


def case_passes(expected: str, verdict: str) -> bool:
    if expected == "match":
        return verdict in (evidence.COMPLETE, evidence.GAPS)
    return verdict == evidence.MISMATCH


def run_evidence(path: Path = EVIDENCE_CASES) -> Path:
    from gbi_rag.present import doc_path

    cases = _load(path)
    q = qn.load()
    out = _out_dir("evidence")
    rows = []
    for case in cases:
        item = q.items[case["question"]]
        file = doc_path(case["doc"])
        if file is None:
            raise FileNotFoundError(f"{case['doc']} isn't in data/sorted/ (run discovery).")
        start = time.time()
        text = evidence.extract_text(file.name, file.read_bytes())  # read like an upload
        res = evidence.check(item, file.name, text, q.items.get(item.parent) if item.parent else None)
        row = {**case, "verdict": res["verdict"], "passed": case_passes(case["expected"], res["verdict"]),
               "about_this_question": res.get("about_this_question"), "requirements": res["requirements"],
               "failed_quotes": res["failed_quotes"], "summary": res.get("summary", ""),
               "excerpts": res.get("excerpts", []), "latency_s": round(time.time() - start, 1)}
        rows.append(row)
        print(f"{case['id']:4} {case['question']:10} expected {case['expected']:8} -> {row['verdict']:28} "
              f"{'PASS' if row['passed'] else 'FAIL'}  failed quotes {len(row['failed_quotes'])}  "
              f"{row['latency_s']}s", flush=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"Saved to {out}")
    return out


# --- report sections for results.md ---


def latest(kind: str) -> Path | None:
    runs = sorted(RUNS.glob(f"{kind}-[0-9]*"))
    return runs[-1] if runs else None


def followup_summary(rows: list[dict], grades: dict) -> dict:
    later = [r for r in rows if r["turn"] > 1]
    g = [grades.get(("followups", r["id"]), {}) for r in later]
    graded = [x for x in g if x.get("correctness", "").strip()]
    cites = [x["citation_ok"].strip().lower() == "yes" for x in g if x.get("citation_ok", "").strip()]
    return {
        "conversations": len({r["conversation"] for r in rows}), "followup_turns": len(later),
        "resolved": sum(bool(r["resolved"]) for r in later) / len(later) if later else None,
        "rewritten": sum(r["rewritten"] for r in later),
        "on_target": sum(bool(r.get("on_target")) for r in later) / len(later) if later else None,
        "graded": len(graded),
        "right": sum(x["correctness"].strip() == "2" for x in graded) / len(graded) if graded else None,
        "right_or_partial": sum(x["correctness"].strip() in ("1", "2") for x in graded) / len(graded) if graded else None,
        "citation_ok": sum(cites) / len(cites) if cites else None,
    }


def evidence_summary(rows: list[dict]) -> dict:
    matched = [r for r in rows if r["expected"] == "match"]
    mismatched = [r for r in rows if r["expected"] == "mismatch"]
    return {"cases": len(rows), "passed": sum(r["passed"] for r in rows) / len(rows) if rows else None,
            "matched_passed": f"{sum(r['passed'] for r in matched)}/{len(matched)}",
            "mismatched_passed": f"{sum(r['passed'] for r in mismatched)}/{len(mismatched)}",
            "failed_quotes": sum(len(r["failed_quotes"]) for r in rows)}


def report_lines(grades: dict) -> tuple[list[str], dict]:
    """Markdown for the v2 sections of results.md, and the numbers for the chart."""
    lines, numbers = [], {}
    run = latest("followups")
    if run:
        rows = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines()]
        s = followup_summary(rows, grades)
        numbers["followups"] = s
        pct = lambda x: "-" if x is None else f"{100 * x:.0f}%"  # noqa: E731
        lines += ["## Follow-up conversations (v2)", "",
                  f"Run `{run.name}`: {s['conversations']} conversations written by us (not from the test set), "
                  f"{s['followup_turns']} follow-up turns that depend on earlier turns. Resolved = the search query "
                  "or the retrieved chunks are about the criterion the follow-up refers to.", "",
                  "| Metric | Follow-up turns |", "|---|---|",
                  f"| Context resolved | {pct(s['resolved'])} |",
                  f"| A retrieved chunk is about that criterion | {pct(s['on_target'])} |",
                  f"| Query rewritten | {s['rewritten']} of {s['followup_turns']} |",
                  f"| Answer fully right | {pct(s['right'])} |",
                  f"| Right or partly right | {pct(s['right_or_partial'])} |",
                  f"| Citation supports the answer | {pct(s['citation_ok'])} |", "",
                  "| Turn | Question | Search query | Resolved | Grade | Reason |", "|---|---|---|---|---|---|"]
        for r in rows:
            gr = grades.get(("followups", r["id"]), {})
            flag = " cite✗" if gr.get("citation_ok", "").strip().lower() == "no" else ""
            q = r["question"].replace("|", "/")
            sq = "(same)" if not r["rewritten"] else r["search_query"].replace("|", "/")
            res = "-" if r["resolved"] is None else ("✓" if r["resolved"] else "✗")
            lines.append(f"| {r['id']} | {q} | {sq} | {res} | {gr.get('correctness', '')}{flag} | "
                         f"{gr.get('reason', '').replace('|', '/')} |")
        lines.append("")
    run = latest("evidence")
    if run:
        rows = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines()]
        s = evidence_summary(rows)
        numbers["evidence"] = s
        lines += ["## Evidence pre-check (v2)", "",
                  f"Run `{run.name}`: {s['cases']} cases, Wake Tech documents read as uploads. A case passes when "
                  "the overall verdict is right (a matching document is \"looks complete\" or \"has gaps\"; a "
                  "mismatched one is \"doesn't match this question\").", "",
                  f"Passed {sum(r['passed'] for r in rows)} of {s['cases']}: matched {s['matched_passed']}, "
                  f"mismatched {s['mismatched_passed']}. Quotes that failed validation: {s['failed_quotes']}.", "",
                  "| Case | Question | Document | Expected | Verdict | Pass | Requirements | Failed quotes |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            reqs = " ".join({"found": "✅", "missing": "❌", "unclear": "❔"}.get(x["status"], "") for x in r["requirements"])
            lines.append(f"| {r['id']} | {r['question']} | {r['doc'].removesuffix('.md')} | {r['expected']} | "
                         f"{r['verdict']} | {'✓' if r['passed'] else '✗'} | {reqs} | {len(r['failed_quotes'])} |")
        failed = [(r["id"], f) for r in rows for f in r["failed_quotes"]]
        if failed:
            lines += ["", "Quotes that failed validation (the model's text was not in the document, so the item "
                      "became \"unclear\"):", ""]
            lines += [f"- {cid}: \"{f['quote'][:160]}\" ({f['requirement'][:60]})" for cid, f in failed]
        lines.append("")
    return lines, numbers
