"""Evaluate a pipeline config on the GBI test questions, and report graded results.

Usage:
    uv run python -m gbi_rag.eval --config v1       # run one config -> data/eval/runs/v1-<timestamp>/
    uv run python -m gbi_rag.eval --config naive
    uv run python -m gbi_rag.eval report            # data/eval/results.md + chart from latest runs + grades.csv

Question content lives in data/eval/ (gitignored): gbi_questions.jsonl, grades.csv, runs/. See ADR 0004.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

from gbi_rag import config
from gbi_rag.generate import REFUSAL, LLMNotReadyError, ask, label
from gbi_rag.retrieve import IndexNotReadyError

QUESTIONS = config.EVAL_DIR / "gbi_questions.jsonl"
RUNS = config.EVAL_DIR / "runs"
GRADES = config.EVAL_DIR / "grades.csv"
ANALYSIS = config.EVAL_DIR / "analysis.md"
RESULTS = config.EVAL_DIR / "results.md"
CHART = config.EVAL_DIR / "naive-vs-v1.png"
WARMUP = "What is Green Globes?"
GRADE_FIELDS = ["config", "id", "correctness", "citation_ok", "caveat_ok", "abstain_ok", "reason"]


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Create it from data/reference/ (see docs/setup.md).")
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
    retrieved_labels = {label(c) for c in result["sources"]}
    return {
        **{f: item[f] for f in ("id", "source", "question", "expected_answer", "expected_docs", "caveat", "answerable")},
        "answer": result["answer"],
        "refused": result["answer"].strip() == REFUSAL,
        "cited": result["cited"],
        "cited_unknown": [c for c in result["cited"] if c not in retrieved_labels],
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
    }


def write_answers_md(rows: list[dict], path: Path) -> None:
    """Readable dump for grading: question, expected, answer, citations, top-5 chunks."""
    lines = [f"# Answers ({path.parent.name})", ""]
    for r in rows:
        lines += [f"## {r['id']}: {r['question']}", "", f"**Expected:** {r['expected_answer']}",
                  f"**Expected docs:** {', '.join(r['expected_docs']) or '(none: out of scope)'}", "",
                  "**Answer:**", "", r["answer"], "",
                  f"**Cited:** {', '.join(r['cited']) or '(none)'}  ",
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


def run(pipeline: str, k: int = config.TOP_K) -> Path:
    items = load_questions()
    out_dir = RUNS / f"{pipeline}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)
    ask(WARMUP, k=k, pipeline=pipeline)  # load the embedder and the LLM so latency is per question
    rows = []
    for i, item in enumerate(items, 1):
        row = run_one(item, pipeline, k)
        rows.append(row)
        print(f"[{i}/{len(items)}] {item['id']:4} hit={row['hit']!s:5} refused={row['refused']!s:5} "
              f"{row['latency_s']:5.1f}s {row['prompt_tokens']} tok", flush=True)
    with open(out_dir / "results.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    m = {"config": pipeline, "k": k, "model": config.LLM_MODEL, **metrics(rows)}
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    write_answers_md(rows, out_dir / "answers.md")
    print(json.dumps(m, indent=2))
    print(f"Saved to {out_dir}")
    return out_dir


# --- report ---


def latest_run(pipeline: str) -> Path:
    runs = sorted(RUNS.glob(f"{pipeline}-*"))
    if not runs:
        raise FileNotFoundError(f"No {pipeline} run in {RUNS}. Run: uv run python -m gbi_rag.eval --config {pipeline}")
    return runs[-1]


def load_grades(path: Path = GRADES) -> dict[tuple[str, str], dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Grade the answers first (see docs/setup.md).")
    with open(path, newline="") as f:
        return {(r["config"], r["id"]): r for r in csv.DictReader(f)}


def _yes(value: str) -> bool | None:
    return {"1": True, "yes": True, "true": True, "0": False, "no": False, "false": False}.get(value.strip().lower())


def summarize(rows: list[dict], grades: dict, pipeline: str, m: dict) -> dict:
    """Automatic metrics plus graded ones, as fractions (None when nothing applies)."""
    g = [grades[(pipeline, r["id"])] for r in rows if (pipeline, r["id"]) in grades]
    ans = [x for x in g if x["id"].startswith("Q")]

    def rate(xs, field):
        vals = [_yes(x[field]) for x in xs if _yes(x[field]) is not None]
        return sum(vals) / len(vals) if vals else None

    correctness = [int(x["correctness"]) for x in ans if x["correctness"].strip()]
    return {
        "hit_at_5": m["hit_at_5"],
        "right": sum(c == 2 for c in correctness) / len(correctness) if correctness else None,
        "right_or_partial": sum(c >= 1 for c in correctness) / len(correctness) if correctness else None,
        "correctness_mean": sum(correctness) / len(correctness) if correctness else None,
        "citation_ok": rate(ans, "citation_ok"),
        "caveat_ok": rate([x for x in ans if x["id"] in ("Q10", "Q11", "Q12")], "caveat_ok"),
        "abstain_ok": rate([x for x in g if x["id"].startswith("X")], "abstain_ok"),
        "latency_median_s": m["latency_median_s"],
        "latency_p90_s": m["latency_p90_s"],
        "prompt_tokens_max": m["prompt_tokens_max"],
    }


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def write_chart(summaries: dict[str, dict], path: Path) -> None:
    """Grouped bars, naive vs v1, on the quality metrics (all 0-100%)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_shown = [("hit_at_5", "Retrieval\nhit@5"), ("right", "Answer fully\nright"),
                     ("citation_ok", "Citation\nsupports answer"), ("caveat_ok", "Caveat flagged\n(Q10-Q12)"),
                     ("abstain_ok", "Declined\nout-of-scope")]
    colors = {"naive": "#257de0", "v1": "#f47230"}  # validated categorical slots 1-2
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    width = 0.38
    xs = range(len(metrics_shown))
    for j, (pipeline, color) in enumerate(colors.items()):
        vals = [100 * (summaries[pipeline][key] or 0) for key, _ in metrics_shown]
        bars = ax.bar([x + (j - 0.5) * width for x in xs], vals, width, label=pipeline, color=color,
                      edgecolor="white", linewidth=2)  # 2px surface gap between adjacent bars
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=9,
                    color="#1f2933")
    ax.set_xticks(list(xs), [name for _, name in metrics_shown], fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", ncols=2, fontsize=10)
    ax.set_title("gbi-rag: naive baseline vs v1 (16 GBI test questions + 4 out-of-scope)", fontsize=12,
                 loc="left", color="#1f2933")
    fig.text(0.01, 0.01, f"Same corpus, embeddings ({config.EMBED_MODEL}) and LLM ({config.LLM_MODEL}). "
             "Graded by reading each answer.", fontsize=8, color="#52606d")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def report() -> Path:
    grades = load_grades()
    runs, rows, summaries = {}, {}, {}
    for pipeline in config.PIPELINES:
        runs[pipeline] = latest_run(pipeline)
        rows[pipeline] = [json.loads(x) for x in (runs[pipeline] / "results.jsonl").read_text().splitlines()]
        m = json.loads((runs[pipeline] / "metrics.json").read_text())
        summaries[pipeline] = summarize(rows[pipeline], grades, pipeline, m)
    s = summaries
    lines = [
        "# gbi-rag evaluation: naive vs v1", "",
        f"Generated by `uv run python -m gbi_rag.eval report` on {datetime.now():%Y-%m-%d %H:%M}. "
        f"Runs: `{runs['naive'].name}`, `{runs['v1'].name}`. NDA: keep in `data/`.", "",
        f"Same corpus (98 docs), embeddings (`{config.EMBED_MODEL}`), LLM (`{config.LLM_MODEL}`, "
        f"num_ctx {config.LLM_NUM_CTX}) and top-k ({config.TOP_K}). 16 GBI test questions plus 4 out-of-scope "
        "questions of ours. Answers graded by reading each one against the expected answer and the retrieved chunks.",
        "", f"![naive vs v1]({CHART.name})", "",
        "## Headline", "",
        "| Metric | naive | v1 |", "|---|---|---|",
        f"| Retrieval hit@5 (expected doc in top 5, 16 Qs) | {_pct(s['naive']['hit_at_5'])} | {_pct(s['v1']['hit_at_5'])} |",
        f"| Answer fully right (16 Qs) | {_pct(s['naive']['right'])} | {_pct(s['v1']['right'])} |",
        f"| Right or partly right (16 Qs) | {_pct(s['naive']['right_or_partial'])} | {_pct(s['v1']['right_or_partial'])} |",
        f"| Mean correctness (0-2) | {s['naive']['correctness_mean']:.2f} | {s['v1']['correctness_mean']:.2f} |",
        f"| Citation supports the answer (16 Qs) | {_pct(s['naive']['citation_ok'])} | {_pct(s['v1']['citation_ok'])} |",
        f"| Caveat flagged (Q10 expiry, Q11 dates, Q12 conflict) | {_pct(s['naive']['caveat_ok'])} | {_pct(s['v1']['caveat_ok'])} |",
        f"| Declined out-of-scope (4 Qs) | {_pct(s['naive']['abstain_ok'])} | {_pct(s['v1']['abstain_ok'])} |",
        f"| Latency median / p90 (s) | {s['naive']['latency_median_s']} / {s['naive']['latency_p90_s']} | "
        f"{s['v1']['latency_median_s']} / {s['v1']['latency_p90_s']} |",
        f"| Max prompt tokens (of {config.LLM_NUM_CTX}) | {s['naive']['prompt_tokens_max']} | {s['v1']['prompt_tokens_max']} |",
        "", "## Per question", "",
        "| Q | Question | naive hit | naive grade | v1 hit | v1 grade | v1 reason |", "|---|---|---|---|---|---|---|",
    ]
    by_id = {p: {r["id"]: r for r in rows[p]} for p in rows}
    for qid in by_id["v1"]:
        cells = []
        for p in config.PIPELINES:
            r, gr = by_id[p][qid], grades.get((p, qid), {})
            grade = gr.get("correctness", "") if qid.startswith("Q") else ("declined" if _yes(gr.get("abstain_ok", "")) else "answered")
            flags = "".join(f" {name}" for name, field in (("cite✗", "citation_ok"), ("caveat✗", "caveat_ok"))
                            if _yes(gr.get(field, "")) is False)
            cells += ["-" if r["hit"] is None else ("✓" if r["hit"] else "✗"), f"{grade}{flags}"]
        question = by_id["v1"][qid]["question"].replace("|", "/")
        lines.append(f"| {qid} | {question} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
                     f"{grades.get(('v1', qid), {}).get('reason', '').replace('|', '/')} |")
    lines += ["", "Grades: correctness 2 right, 1 partial, 0 wrong. ✓/✗ = expected doc in the top 5. "
              "cite✗ = no cited chunk supports the answer. caveat✗ = expiry/dates/conflict not flagged.", ""]
    lines += ["## Failures and why", ""]
    for p in config.PIPELINES:
        bad = [gr for (cfg, _), gr in sorted(grades.items()) if cfg == p and (
            (gr["id"].startswith("Q") and gr["correctness"].strip() != "2") or _yes(gr.get("abstain_ok", "")) is False
            or _yes(gr.get("caveat_ok", "")) is False or _yes(gr.get("citation_ok", "")) is False)]
        lines.append(f"**{p}** ({len(bad)}):")
        lines += [f"- {gr['id']}: {gr['reason']}" for gr in bad] or ["- none"]
        lines.append("")
    if ANALYSIS.exists():
        lines += [ANALYSIS.read_text().strip(), ""]
    RESULTS.write_text("\n".join(lines))
    write_chart(summaries, CHART)
    print(f"Wrote {RESULTS} and {CHART}")
    return RESULTS


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m gbi_rag.eval", description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["run", "report"], default="run")
    parser.add_argument("--config", choices=config.PIPELINES, default=config.PIPELINE)
    parser.add_argument("--k", type=int, default=config.TOP_K)
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            report()
        else:
            run(args.config, args.k)
    except (FileNotFoundError, IndexNotReadyError, LLMNotReadyError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
