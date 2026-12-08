"""Evaluate a pipeline config on the GBI test questions, and report graded results.

Usage:
    uv run python -m gbi_rag.eval --config v2       # run one config (the default) -> data/eval/runs/v2-<timestamp>/
    uv run python -m gbi_rag.eval --config naive    # also: v1.1, v1.1-nostruct, v1.1+hybrid, v1.1+hybrid-nostruct
    uv run python -m gbi_rag.eval followups         # v2 follow-up conversations (see gbi_rag.eval_v2)
    uv run python -m gbi_rag.eval evidence          # v2 evidence pre-check cases
    uv run python -m gbi_rag.eval report            # data/eval/results.md + charts from latest runs + grades.csv

Question content lives in data/eval/ (gitignored): gbi_questions.jsonl, grades.csv, runs/. See ADR 0004, 0005, 0006.
"""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
import sys
from datetime import datetime
from pathlib import Path

from gbi_rag import config
from gbi_rag.generate import LLMNotReadyError, answer_words, ask, label
from gbi_rag.present import display_label
from gbi_rag.retrieve import IndexNotReadyError

QUESTIONS = config.EVAL_DIR / "gbi_questions.jsonl"
RUNS = config.EVAL_DIR / "runs"
GRADES = config.EVAL_DIR / "grades.csv"
ANALYSIS = config.EVAL_DIR / "analysis.md"
RESULTS = config.EVAL_DIR / "results.md"
CHART = config.EVAL_DIR / "eval-configs.png"
WARMUP = "What is Green Globes?"
DEV_QUESTIONS = config.EVAL_DIR / "dev_questions.jsonl"
# Config name -> (pipeline, config overrides). Run folders are named <config>-<timestamp>.
# Overrides are explicit (not relative to the defaults), so a run's name always means the same settings.
VARIANTS = {
    "naive": ("naive", {}),
    "v1.1": ("v1", {"HYBRID": False, "STRUCTURED": True}),
    "v1.1-nostruct": ("v1", {"HYBRID": False, "STRUCTURED": False}),
    "v1.1+hybrid": ("v1", {"HYBRID": True, "STRUCTURED": True}),
    "v1.1+hybrid-nostruct": ("v1", {"HYBRID": True, "STRUCTURED": False}),
    # ADR 0006: the same settings as v1.1, run on the v2 code (two-part rule, pinned named question).
    "v2": ("v1", {"HYBRID": False, "STRUCTURED": True}),
}
# Configs in the report, in order. "v1.0" is the ADR 0004 run (folder v1-<timestamp>), kept for comparison.
REPORTED = ["naive", "v1.0", "v1.1+hybrid", "v1.1+hybrid-nostruct", "v1.1-nostruct", "v1.1", "v2"]
CHARTED = ["naive", "v1.0", "v1.1", "v2"]  # the main line of configs; the table has all of them
V2_CHART = config.EVAL_DIR / "v2-checks.png"
RUN_PREFIX = {"v1.0": "v1"}
GRADE_FIELDS = ["config", "id", "correctness", "citation_ok", "caveat_ok", "abstain_ok", "reason"]


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Copy it from the team's shared copy into data/eval/ "
                                "(README, Quickstart step 7; format in docs/setup.md#evaluation).")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (p90 of 20 values is the 18th smallest)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def score_retrieval(item: dict, retrieved: list[dict]) -> dict:
    """hit@k: any expected doc in the top k. all_required: every required doc in the top k."""
    docs = [c.get("doc_file") for c in retrieved]
    return {
        "hit": any(d in docs for d in item["expected_docs"]) if item["expected_docs"] else None,
        "all_required": all(d in docs for d in item["required_docs"]) if item["required_docs"] else None,
        "first_hit_rank": next((i for i, d in enumerate(docs, 1) if d in item["expected_docs"]), None),
    }


def run_one(item: dict, pipeline: str, k: int) -> dict:
    result = ask(item["question"], k=k, pipeline=pipeline)
    sent_labels = {label(c) for c in result["used"]}
    return {
        **{f: item[f] for f in ("id", "source", "question", "expected_answer", "expected_docs", "caveat", "answerable")},
        "answer": result["answer"],
        "raw_answer": result["raw_answer"],
        "status": result["status"],
        "mode": result["mode"],
        "refused": result["status"] != "answered",
        "words": result["words"],
        "cited": result["cited"],
        "cited_sources": [display_label(c) for c in result["sources"]] if pipeline != "naive" else result["cited"],
        "cited_unknown": [c for c in result["cited"] if c not in sent_labels],
        "caveats_shown": result["caveats"],
        "latency_s": result["latency_s"],
        "prompt_tokens": result["prompt_tokens"],
        "estimated_tokens": result["estimated_tokens"],
        "sources_sent": len(result["sources"]),
        **score_retrieval(item, result["retrieved"]),
        "retrieved": [
            {"rank": i, "id": c["id"], "doc_file": c.get("doc_file"), "label": label(c), "score": c["score"],
             "cosine": c["cosine"], "boost": c["boost"], "caveat": c.get("caveat", ""), "text": c["text"]}
            for i, c in enumerate(result["retrieved"], 1)
        ],
    }


def metrics(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    out_of_scope = [r for r in rows if not r["answerable"]]
    lat = [r["latency_s"] for r in rows]
    tokens = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
    words = [r["words"] if "words" in r else answer_words(r.get("answer", "")) for r in rows if not r["refused"]]
    return {
        "questions": len(rows),
        "hit_at_5": sum(r["hit"] for r in answerable) / len(answerable),
        "all_required_at_5": sum(r["all_required"] for r in answerable) / len(answerable),
        "latency_median_s": round(statistics.median(lat), 2),
        "latency_p90_s": round(percentile(lat, 90), 2),
        "prompt_tokens_max": max(tokens) if tokens else None,
        "num_ctx": config.LLM_NUM_CTX,
        "refused_answerable": sum(r["refused"] for r in answerable),
        "refused_out_of_scope": sum(r["refused"] for r in out_of_scope),
        "answers_with_unknown_citation": sum(bool(r["cited_unknown"]) for r in rows),
        "words_median": statistics.median(words) if words else None,
        "words_max": max(words) if words else None,
        "modes": dict(sorted(Counter(r.get("mode", "text") for r in rows).items())),
    }


def write_answers_md(rows: list[dict], path: Path) -> None:
    """Readable dump for grading: question, expected, answer, citations, top-5 chunks."""
    lines = [f"# Answers ({path.parent.name})", ""]
    for r in rows:
        lines += [f"## {r['id']}: {r['question']}", "", f"**Expected:** {r['expected_answer']}",
                  f"**Expected docs:** {', '.join(r['expected_docs']) or '(none: out of scope)'}", "",
                  f"**Status:** {r.get('status', '-')} · mode {r.get('mode', '-')} · {r.get('words', '-')} words", "",
                  "**Answer:**", "", r["answer"], "",
                  f"**Cited:** {' | '.join(r.get('cited_sources') or r['cited']) or '(none)'}  ",
                  f"**Cited but not retrieved:** {', '.join(r['cited_unknown']) or '-'}  ",
                  f"**Caveats shown:** {' | '.join(r['caveats_shown']) or '-'}  ",
                  f"**hit@5:** {r['hit']} · first hit rank {r['first_hit_rank']} · {r['latency_s']} s · "
                  f"{r['prompt_tokens']} prompt tokens", "", "**Retrieved:**", ""]
        for c in r["retrieved"]:
            lines.append(f"{c['rank']}. `{c['label']}` ({c['doc_file']}) score {c['score']} "
                         f"(cos {c['cosine']} + boost {c['boost']})" + (" CAVEAT" if c["caveat"] else ""))
            lines.append("   > " + c["text"][:400].replace("\n", " "))
        lines.append("")
    path.write_text("\n".join(lines))


def run(variant: str, k: int = config.TOP_K, questions: Path = QUESTIONS) -> Path:
    """Run every question through one config. The config's overrides apply only during the run."""
    pipeline, overrides = VARIANTS[variant]
    saved = {key: getattr(config, key) for key in overrides}
    for key, value in overrides.items():
        setattr(config, key, value)
    try:
        items = load_questions(questions)
        out_dir = RUNS / f"{variant}{'-dev' if questions != QUESTIONS else ''}-{datetime.now():%Y%m%d-%H%M%S}"
        out_dir.mkdir(parents=True)
        ask(WARMUP, k=k, pipeline=pipeline)  # load the embedder and the LLM so latency is per question
        rows = []
        for i, item in enumerate(items, 1):
            item = {"source": "dev", "expected_answer": "", "expected_docs": [], "required_docs": [], "caveat": "",
                    "answerable": True, **item}
            row = run_one(item, pipeline, k)
            rows.append(row)
            print(f"[{i}/{len(items)}] {item['id']:4} hit={row['hit']!s:5} {row['status']:11} {row['mode']:10} "
                  f"{row['latency_s']:5.1f}s {row['prompt_tokens']} tok {row['words']} w", flush=True)
        with open(out_dir / "results.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        m = {"config": variant, "pipeline": pipeline, "k": k, "model": config.LLM_MODEL,
             "temperature": config.LLM_TEMPERATURE, "hybrid": config.HYBRID, "structured": config.STRUCTURED,
             **(metrics(rows) if questions == QUESTIONS else {})}
    finally:
        for key, value in saved.items():
            setattr(config, key, value)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    write_answers_md(rows, out_dir / "answers.md")
    print(json.dumps(m, indent=2))
    print(f"Saved to {out_dir}")
    return out_dir


# --- report ---


def latest_run(variant: str) -> Path:
    prefix = RUN_PREFIX.get(variant, variant)
    runs = sorted(RUNS.glob(f"{prefix}-[0-9]*"))
    if not runs:
        raise FileNotFoundError(f"No {variant} run in {RUNS}. Run: uv run python -m gbi_rag.eval --config {variant}")
    return runs[-1]


def load_grades(path: Path = GRADES) -> dict[tuple[str, str], dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Grade the answers first (see docs/setup.md).")
    with open(path, newline="") as f:
        return {(r["config"], r["id"]): r for r in csv.DictReader(f)}


def _yes(value: str) -> bool | None:
    return {"1": True, "yes": True, "true": True, "0": False, "no": False, "false": False}.get(value.strip().lower())


def summarize(rows: list[dict], grades: dict, variant: str, m: dict) -> dict:
    """Automatic metrics plus graded ones, as fractions (None when nothing applies)."""
    g = [grades[(variant, r["id"])] for r in rows if (variant, r["id"]) in grades]
    ans = [x for x in g if x["id"].startswith("Q")]

    def rate(xs, field):
        vals = [_yes(x[field]) for x in xs if _yes(x[field]) is not None]
        return sum(vals) / len(vals) if vals else None

    correctness = [int(x["correctness"]) for x in ans if x["correctness"].strip()]
    # recomputed from the answer so every run (including v1.0) is counted the same way
    words = [answer_words(r["answer"]) for r in rows if r["answerable"] and not r.get("refused")]
    return {
        "hit_at_5": m["hit_at_5"],
        "all_required_at_5": m["all_required_at_5"],
        "right": sum(c == 2 for c in correctness) / len(correctness) if correctness else None,
        "right_or_partial": sum(c >= 1 for c in correctness) / len(correctness) if correctness else None,
        "correctness_mean": sum(correctness) / len(correctness) if correctness else None,
        "citation_ok": rate(ans, "citation_ok"),
        "caveat_ok": rate([x for x in ans if x["id"] in ("Q10", "Q11", "Q12")], "caveat_ok"),
        "abstain_ok": rate([x for x in g if x["id"].startswith("X")], "abstain_ok"),
        "words_median": statistics.median(words) if words else None,
        "latency_median_s": m["latency_median_s"],
        "latency_p90_s": m["latency_p90_s"],
        "prompt_tokens_max": m["prompt_tokens_max"],
    }


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _num(x, fmt="{:.2f}") -> str:
    return "-" if x is None else fmt.format(x)


# Validated categorical palette slots 1-6, in fixed order, never cycled (dataviz validator: adjacent CVD and normal-vision pass).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def write_chart(summaries: dict[str, dict], path: Path) -> None:
    """Grouped bars, one per config, on the quality metrics (all 0-100%)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_shown = [("hit_at_5", "Retrieval\nhit@5"), ("right", "Answer fully\nright"),
                     ("citation_ok", "Citation\nsupports answer"), ("caveat_ok", "Caveat flagged\n(Q10-Q12)"),
                     ("abstain_ok", "Declined\nout-of-scope")]
    names = list(summaries)
    if len(names) > len(COLORS):
        raise ValueError(f"{len(names)} configs but {len(COLORS)} validated colors; chart fewer configs")
    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=200)
    width = 0.8 / len(names)
    xs = range(len(metrics_shown))
    for j, name in enumerate(names):
        vals = [100 * (summaries[name][key] or 0) for key, _ in metrics_shown]
        offset = (j - (len(names) - 1) / 2) * width
        bars = ax.bar([x + offset for x in xs], vals, width, label=name, color=COLORS[j],
                      edgecolor="white", linewidth=2)  # 2px surface gap between adjacent bars
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5,
                    color="#1f2933")
    ax.set_xticks(list(xs), [label for _, label in metrics_shown], fontsize=10)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", ncols=len(names), fontsize=9.5, bbox_to_anchor=(0.5, 1.02))
    ax.set_title("gbi-rag configs on 16 GBI test questions + 4 out-of-scope (%)", fontsize=12, loc="left",
                 color="#1f2933", pad=22)
    fig.text(0.01, 0.01, f"Same corpus, embeddings ({config.EMBED_MODEL}) and LLM ({config.LLM_MODEL}). "
             "Graded by an LLM judge. v1.0 = ADR 0004 run; v1.1 = ADR 0005; v2 = ADR 0006.", fontsize=8, color="#52606d")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def write_v2_chart(numbers: dict, path: Path) -> None:
    """One bar per v2 check (0-100%), single series, direct labels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bars = []
    if "followups" in numbers:
        f = numbers["followups"]
        n = f["followup_turns"]
        bars += [(f"Follow-up context\nresolved ({n} turns)", f["resolved"]),
                 (f"Follow-up answer\nfully right ({f['graded']})", f["right"]),
                 (f"Follow-up citation\nsupports answer", f["citation_ok"])]
    if "evidence" in numbers:
        e = numbers["evidence"]
        bars += [(f"Evidence verdict\nright ({e['cases']} cases)", e["passed"])]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    vals = [100 * (v or 0) for _, v in bars]
    drawn = ax.bar(range(len(bars)), vals, 0.55, color=COLORS[0], edgecolor="white", linewidth=2)
    for b, v in zip(drawn, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=9,
                color="#1f2933")
    ax.set_xticks(range(len(bars)), [label for label, _ in bars], fontsize=9.5)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("v2 checks: follow-up conversations and evidence pre-check", fontsize=12, loc="left",
                 color="#1f2933", pad=12)
    fig.text(0.01, 0.01, f"Local {config.LLM_MODEL}, temperature 0. Our own conversations and Wake Tech "
             "documents, not the GBI test set. Graded by an LLM judge.", fontsize=8, color="#52606d")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


ROWS = [
    ("Retrieval hit@5 (expected doc in top 5, 16 Qs)", "hit_at_5", _pct),
    ("All required docs in top 5 (16 Qs)", "all_required_at_5", _pct),
    ("Answer fully right (16 Qs)", "right", _pct),
    ("Right or partly right (16 Qs)", "right_or_partial", _pct),
    ("Mean correctness (0-2)", "correctness_mean", _num),
    ("Citation supports the answer (16 Qs)", "citation_ok", _pct),
    ("Caveat flagged in answer or app warning (Q10-Q12)", "caveat_ok", _pct),
    ("Declined out-of-scope (4 Qs)", "abstain_ok", _pct),
    ("Answer length, median words (answered Qs)", "words_median", lambda x: _num(x, "{:.0f}")),
    ("Latency median (s)", "latency_median_s", lambda x: _num(x, "{}")),
    ("Latency p90 (s)", "latency_p90_s", lambda x: _num(x, "{}")),
    ("Max prompt tokens (of 8192)", "prompt_tokens_max", lambda x: _num(x, "{}")),
]


def report(configs: list[str] = REPORTED) -> Path:
    grades = load_grades()
    runs, rows, summaries, metas = {}, {}, {}, {}
    for name in configs:
        runs[name] = latest_run(name)
        rows[name] = [json.loads(x) for x in (runs[name] / "results.jsonl").read_text().splitlines()]
        metas[name] = json.loads((runs[name] / "metrics.json").read_text())
        summaries[name] = summarize(rows[name], grades, name, metas[name])
    header = "| Metric | " + " | ".join(configs) + " |"
    lines = [
        "# gbi-rag evaluation", "",
        f"Generated by `uv run python -m gbi_rag.eval report` on {datetime.now():%Y-%m-%d %H:%M}. NDA: keep in `data/`.",
        "", "Runs: " + ", ".join(f"{n} `{runs[n].name}`" for n in configs) + ".", "",
        f"Same corpus (98 docs), embeddings (`{config.EMBED_MODEL}`), LLM (`{config.LLM_MODEL}`, num_ctx "
        f"{config.LLM_NUM_CTX}) and top-k ({config.TOP_K}). 16 GBI test questions plus 4 out-of-scope questions of "
        "ours. Answers graded by an LLM judge against the expected answer and the retrieved chunks.", "",
        "| Config | What it is |", "|---|---|",
        "| naive | v0 baseline: 800-char windows, cosine top-5, v0 prompt |",
        "| v1.0 | ADR 0004: structure-aware chunks, boosts, `[S#]` citations (temperature 0.1) |",
        "| v1.1+hybrid | ADR 0005 with hybrid BM25 + embedding search (RRF), JSON answers |",
        "| v1.1+hybrid-nostruct | ADR 0005 with hybrid search and plain-text answers |",
        "| v1.1-nostruct | ADR 0005 default retrieval with plain-text answers instead of JSON |",
        "| v1.1 | ADR 0005 default: text fixes, group totals, embeddings + boosts, per-doc cap, path filter, "
        "JSON answers validated in code, temperature 0 |",
        "| v2 | ADR 0006: v1.1 settings on the v2 code (two-part questions rule, named question always kept) |",
        "", f"![configs]({CHART.name})", "", "## Headline", "", header, "|---" * (len(configs) + 1) + "|",
    ]
    for title, key, fmt in ROWS:
        lines.append(f"| {title} | " + " | ".join(fmt(summaries[n][key]) for n in configs) + " |")
    lines += ["", "## Per question", "", "Grades: correctness 2 right, 1 partial, 0 wrong; for X questions "
              "`declined`/`answered`. ✓/✗ = expected doc in the top 5. cite✗ = no cited source supports the answer. "
              "caveat✗ = expiry/dates/conflict not flagged.", "",
              "| Q | Question | " + " | ".join(configs) + f" | {configs[-1]} reason |",
              "|---" * (len(configs) + 3) + "|"]
    by_id = {n: {r["id"]: r for r in rows[n]} for n in configs}
    for qid in by_id[configs[-1]]:
        cells = []
        for n in configs:
            r, gr = by_id[n].get(qid), grades.get((n, qid), {})
            if r is None:
                cells.append("-")
                continue
            grade = gr.get("correctness", "") if qid.startswith("Q") else (
                "declined" if _yes(gr.get("abstain_ok", "")) else "answered")
            flags = "".join(f" {flag}" for flag, field in (("cite✗", "citation_ok"), ("caveat✗", "caveat_ok"))
                            if _yes(gr.get(field, "")) is False)
            hit = "" if r["hit"] is None else ("✓ " if r["hit"] else "✗ ")
            cells.append(f"{hit}{grade}{flags}")
        question = by_id[configs[-1]][qid]["question"].replace("|", "/")
        reason = grades.get((configs[-1], qid), {}).get("reason", "").replace("|", "/")
        lines.append(f"| {qid} | {question} | " + " | ".join(cells) + f" | {reason} |")
    lines += ["", "## Failures and why", ""]
    for n in configs:
        bad = [gr for (cfg, _), gr in sorted(grades.items()) if cfg == n and (
            (gr["id"].startswith("Q") and gr["correctness"].strip() != "2") or _yes(gr.get("abstain_ok", "")) is False
            or _yes(gr.get("caveat_ok", "")) is False or _yes(gr.get("citation_ok", "")) is False)]
        lines.append(f"**{n}** ({len(bad)}):")
        lines += [f"- {gr['id']}: {gr['reason']}" for gr in bad] or ["- none"]
        lines.append("")
    if DEV_QUESTIONS.exists():
        lines += ["## Dev questions used for tuning", "",
                  "Written by us, not from the test set. Prompt wording and the evidence threshold were tuned on "
                  "these only.", ""]
        lines += [f"- {d['id']}: {d['question']}" for d in load_questions(DEV_QUESTIONS)]
        lines.append("")
    from gbi_rag.eval_v2 import report_lines

    v2_lines, v2_numbers = report_lines(grades)
    if v2_lines:
        lines += v2_lines[:1] + ([f"![v2 checks]({V2_CHART.name})", ""] if v2_numbers else []) + v2_lines[1:]
    if ANALYSIS.exists():
        lines += [ANALYSIS.read_text().strip(), ""]
    RESULTS.write_text("\n".join(lines))
    write_chart({n: summaries[n] for n in CHARTED if n in summaries}, CHART)
    if v2_numbers:
        write_v2_chart(v2_numbers, V2_CHART)
    print(f"Wrote {RESULTS} and {CHART}")
    return RESULTS


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m gbi_rag.eval", description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["run", "report", "followups", "evidence"], default="run")
    parser.add_argument("--config", choices=list(VARIANTS), default="v2")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--dev", action="store_true", help="run the dev questions (tuning only) instead of the test set")
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            report()
        elif args.command in ("followups", "evidence"):
            from gbi_rag import eval_v2

            (eval_v2.run_followups if args.command == "followups" else eval_v2.run_evidence)()
        else:
            run(args.config, args.k, DEV_QUESTIONS if args.dev else QUESTIONS)
    except (FileNotFoundError, IndexNotReadyError, LLMNotReadyError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
