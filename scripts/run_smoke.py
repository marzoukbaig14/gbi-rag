"""Smoke test: run every question in eval/questions.jsonl through ask().

Prints each question, the answer, and the pages it cited, then a short summary.
Needs Ollama running and the index built.

Usage: uv run python scripts/run_smoke.py
"""

import json
import sys
from pathlib import Path

from gbi_rag.generate import REFUSAL, LLMNotReadyError, ask
from gbi_rag.retrieve import IndexNotReadyError

QUESTIONS = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


def main() -> int:
    items = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]
    passed = 0
    for i, item in enumerate(items, start=1):
        try:
            result = ask(item["question"])
        except (IndexNotReadyError, LLMNotReadyError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        answer = result["answer"]
        refused = answer.strip() == REFUSAL
        if item.get("answerable", True):
            ok = not refused and bool(result["cited"])
            check = "answered with citations" if ok else "expected a cited answer"
        else:
            ok = refused
            check = "refused correctly" if ok else "expected the exact refusal"
        passed += ok

        print(f"\n[{i}/{len(items)}] {item['question']}")
        print(f"Expected: {item['expected']}")
        print(f"Answer:\n{answer}")
        print(f"Cited: {', '.join(result['cited']) or '(none)'}")
        print(f"Check: {'PASS' if ok else 'CHECK'} ({check})")

    print(f"\nSummary: {passed}/{len(items)} passed the basic checks.")
    print("Basic checks only test citation/refusal behavior; read the answers to judge correctness.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
