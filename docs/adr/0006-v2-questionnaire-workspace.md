# ADR 0006: v2 questionnaire workspace, follow-ups and evidence pre-check

Status: Accepted

## Context

- v1.1 (ADR 0005, tag `demo-v1.1`) answers questions about NC 2021 with citations, but it is a chat box. A Green Globes project team works through a questionnaire: pick paths, answer each question, collect documents, watch the score.
- The manual's 74 credit-group docs hold everything a questionnaire needs: question numbers and text, answer options with points (`Scoring:` lines), "only visible if" conditions, recommended documents and assessment guidance. The overview doc gives the 1,000-point scale, the N/A rule and the certification minimum.
- The converted text is imperfect. Some headings are garbled or lost, some scoring tables are flattened, and the manual's achievement-level table (Table 1) didn't survive conversion.
- Follow-up messages ("what proof does this question need?") fail in v1.1, because retrieval sees only the latest message.
- Teams want to know whether a document they have supports a question before an assessor sees it.

## Decision

### Questionnaire model (`gbi_rag/questionnaire.py`)

- **Parsed from the criteria docs in code, at runtime.** No LLM is used, and nothing is stored outside `data/`.
- **Items:** every `###` question and `####` sub-question, with:
  - number, text, area and credit group
  - answer options: label, points, and the points the option makes applicable (`max`)
  - a visibility condition
  - recommended documents and assessment guidance
- **Options come from the `Scoring:` line.** Three forms are parsed:
  - `label = p (max m); ...`
  - the table form `Score Points | label | p | m | ...`, which may wrap over several lines
  - the headerless `Yes | 2 | 2 | No | 0 | 2`

  If none parses, the options come from `• label (N points)` bullets. If those fail too, the question is typed in as points, up to the group's unparsed remainder.
- **Conditions.** A "Criterion only visible if X is answered with "…"" line belongs to the heading that follows it. It may wrap, or sit inside a scoring line.
  - X is a question, or a credit group whose path selector is a scoring line before its first question (3.1.1: Path A/B/C).
  - Condition text is matched to options loosely: exact or prefix match, then the path letter, then a common prefix of at least 6 characters. That's because the conversion cuts lines and changes dashes.
  - A condition whose target has no parsed options gets its choices from the condition texts themselves.
  - Sub-questions inherit their parent's visibility.
- **Repairs for the conversion,** each found by comparing a group's parsed total with the `points_available` in its header:
  - a path scoring line found under a path sub-heading moves to its base question
  - a selector whose heading was lost is recreated
  - a heading made from a cross-reference to another group's number is kept under its own group and flagged
  - duplicate garbled headings are dropped in favor of the real `(ANSI #…)` heading
  - a question that only sets context for its scored sub-questions is not scored itself
- **Parse quality.** `uv run python -m gbi_rag.questionnaire` reports it. With every path at its best, 68 of 74 groups add up exactly to their header total.
  - 2 groups parse over their total. They are capped (below).
  - 4 groups parse 1 to 8 points under. The workspace shows "parsed X of Y points" on those groups.

### Scoring assumptions (all estimates)

The score is labeled **"Estimate, not an official rating."** An assessor's review, partial credit and N/A validation can all change it.

1. **A picked option** earns its points and makes its `max` applicable.
2. **N/A** options carry `max 0`. They take the question out of the denominator, as the overview doc describes: the applicable total is the 1,000-point scale minus the N/A points.
3. **Unanswered visible questions** count as applicable with 0 earned. This is the official formula: every point stays in the denominator until it is answered N/A.
4. **Hidden questions** count for nothing. Their path or parent condition isn't met.
5. **Path selectors** score their own option. A path that can earn less than the group total carries the difference as its own `max` with 0 points, so the group's applicable total stays the same whichever path is picked.
6. **While a path choice is open,** the group's applicable points are its header total. Every path is still possible.
7. **Each group is capped at its header total, and each section at its Table 3 maximum,** for applicable points; earned is capped at applicable. Three sections cap their groups below the groups' own totals, and the 37 sections add up to the 1,000-point scale. The caps also guard against over-parsed groups and against "OR" alternatives that the text doesn't mark as conditional.
8. **Two percentages are shown:**
   - the official-formula estimate: earned ÷ applicable, with unanswered counted
   - the estimate over answered questions only

   The projected rating uses the first.
9. **Achievement levels,** as a share of applicable points:

   | Level | Share of applicable points | Source of the boundary |
   |---|---|---|
   | One Green Globes | 35% | manual overview |
   | Two Green Globes | 55% | GBI's published levels; not in our corpus (Table 1 was lost in conversion) |
   | Three Green Globes | 70% | Wake Tech OAC deck ("70% minimum") |
   | Four Green Globes | 85% | Wake Tech OAC deck |

   Below 35% shows "below certification". The 55% boundary is consistent with how the project's own meeting records describe its projected score.
10. **Partial credit isn't modeled.** The manual lets assessors award it at their discretion.

### Workspace (`gbi_rag/workspace.py`, app page "Workspace", the default)

- **Project setup:**
  - a name
  - the program, fixed to NC 2021
  - the path choices that drive visibility. These are every selector or question that some condition depends on, listed by group.
- **Navigation:** area → credit group → question, with answered/visible progress per area.
- **Each question shows:**
  - number, text and points
  - answer options
  - recommended documents
  - guidance in an expander
  - the linked Wake Tech docs
- **Live score:** per area and in total, with the projected rating.
- **Assistant side panel:** the same pipeline as the Ask page, focused on the current question. It uses the v1 focus boost and compact sources.
- **Projects** are JSON under `data/projects/` (gitignored), with save, load and delete. Export a summary as CSV or Markdown.
- **"All questions" table:** filterable by area, status and answer, with CSV export. It replaces the separate checklist idea.
- **Never indexed:** projects, answers and uploads are never added to Chroma.

### Follow-ups and chat (`gbi_rag/conversation.py`)

- **History order fixed.** Prior turns now go before the current question. The JSON retry's correction turn still goes after the model's bad reply.
- **Query rewrite:**
  - A message is context-dependent if it has a pronoun or deictic ("this", "that", "it", "they", "the question", "what about") and no question or criterion number of its own.
  - Such a message is rewritten into a standalone search query by local Qwen at temperature 0, given the last 3 turns and the focused question.
  - The rewrite is used for retrieval only. The model still answers the user's own words, with the history in front.
  - A rewrite shorter than 3 characters, or longer than 4 times the message (at least 250 characters allowed), is discarded, and the original is used.
  - Debug shows the rewritten query.
- **Questions about the questionnaire itself** ("list all questions", "how many points in total") are answered in code from the questionnaire model, with a pointer to the workspace. Retrieval can't enumerate.
- **Two-part questions:** a new prompt rule says to answer both parts, or answer one and say what to ask next. A second rule says the manual's Recommended Documents list answers questions about proof or documents to submit. These are prompt changes, so the main eval is re-run.
- **Named sub-questions:** a question named in the message is always kept in the top 5 (v1.1). A sub-question written inside its parent's chunk has no chunk of its own, so its nearest parent question's chunk is kept instead.

### Evidence pre-check (`gbi_rag/evidence.py`)

- **Upload:** PDF, docx, md or txt, up to 10 MB.
  - Text is extracted in memory with the existing pypdf and python-docx dependencies.
  - It is never written to disk and never indexed. The project JSON stores only the result and the file name.
- **Requirements:** the question's recommended documents, one requirement each, plus the question itself. A sub-question with no list of its own uses its parent question's. The assessment guidance, and for a sub-question the parent question's text, are passed as context.
- **Long uploads** are cut into ~1,500-character pieces. The pieces most similar to the question, its guidance and its requirements (same embedder as the index) are kept until the prompt fits `num_ctx`.
- **Local Qwen with a JSON schema:**
  - per requirement: status (found / missing / unclear), a short quote, and where it was found
  - plus whether the document is about this question
- **Validated in code:**
  - A quote must appear in the upload, after whitespace, case and punctuation normalization. Otherwise its requirement becomes "unclear" and the failure is recorded.
  - The verdict is computed in code, not taken from the model:
    - "doesn't match this question" if the model says the document is about something else
    - "looks complete" if every requirement is found
    - "has gaps" otherwise, including an on-topic document where nothing is found yet
- **Display:** a status badge on the question and counts in the area progress. Every result carries the note "Pre-check only. Not an official Green Globes assessment."

### Wake Tech demo project (`gbi_rag/demo.py`)

- **"Load Wake Tech demo project"** builds a project from two sources:
  - a pre-fill file, `data/reference/demo_prefill.json` (gitignored, because it holds project facts)
  - the manual's links from each credit group to Wake Tech docs
- **Answers are pre-filled only where a Wake Tech doc states the outcome clearly,** such as a chosen path, or a count or percentage that falls into one option. Everything else is left blank.
- **Linked docs** are attached as evidence to the question their file name starts with, or to the group's first question. They're read from `data/sorted/` at runtime.
- **What is pre-filled and why:** see "Demo pre-fill" below. The question numbers and the kind of source are listed here; the figures stay in `data/reports/demo-prefill.md`.

## Consequences

- The workspace depends on the converted text. Parse gaps are visible, and `python -m gbi_rag.questionnaire` reports them, but a few questions may show wrong options until the source text is fixed.
- New modules: `questionnaire`, `workspace`, `conversation`, `evidence`, `demo`. No new dependencies.
- Follow-ups add one LLM call (about 1 s) for context-dependent messages only.
- The evidence pre-check judges whether a document is the right kind and addresses the question. It does not count items or check thresholds, so a log that covers the topic but has a gap inside it can still read "looks complete". The badge text and the note say "pre-check only" for that reason.
- New evals: follow-up conversations, evidence cases, and unit tests of the scoring math. The main eval is re-run for the prompt change.

## Demo pre-fill

Only answers a Wake Tech document states outright are pre-filled. The values and the quoted reasons are in `data/reference/demo_prefill.json`, and each build writes `data/reports/demo-prefill.md`. Both stay in `data/`.

| Question | What is pre-filled | Why |
|---|---|---|
| 1.3.1 | path choice | The June 2023 OAC deck's outstanding documentation names this path's question, and the deck includes a document for that path |
| 1.5.1 | path choice | The June deck's outstanding documentation names this path's commissioning documents |
| 3.3.1.3 | path choice | The June deck's on-site verification names this path, and the building type rules out the other two |
| 3.4.1.2 | path choice | The June deck's on-site verification names this path's PV check |
| 5.2.1.1 | count range | The June deck's materials tracking status gives the count and the points. A newer tracking log lists more products. The conflict is noted on the answer, and the deck's figure is used because it states the scored outcome |
| 5.2.1.2 | count range | The June deck gives the count at the maximum, and the newer log's count is in the same top range |
| 5.6.1.4 | percentage range | The construction waste report in the June deck gives the recycled share |

**Not pre-filled:**
- The flooring VOC question (6.2.1.3). Its compliance log shows two products without a compliance check, so the answer isn't clear. The log is attached instead, for the team to review. The pre-check rates it "looks complete", because its requirements are the recommended document and the question, not a product-by-product compliance count; that limit is noted under Consequences.
- Items the deck lists as "to confirm" or "may lose points".
- Everything with no Wake Tech document.

**Evidence:** the 23 converted Wake Tech docs the manual links to are attached to the question their file name starts with, or to its nearest scored parent. They show as "attached" until **Check** runs the pre-check on them.

## Results

Full tables in `data/eval/results.md` (NDA, not committed). Grades are by an LLM judge with the ADR 0004 rubric.

| Check | Result |
|---|---|
| Main eval, `v2` vs `v1.1` (16 GBI questions + 4 out-of-scope) | No regression: same graded outcome on every question. Fully right 81%, right or partly right 100%, citations 100%, caveats 2 of 3, out-of-scope declined 3 of 4, hit@5 100%. Median latency 3.0 s (v1.1: 2.7 s). |
| Follow-ups (5 conversations of ours, 9 follow-up turns) | Context resolved 9 of 9; fully right 5 of 9; right or partly right 7 of 9; citations support 7 of 8 answered. |
| Evidence pre-check (10 cases: 5 matched, 5 mismatched) | Verdict right 10 of 10. No quote failed validation. |
| Scoring and visibility | Unit tests on an invented credit group (`tests/test_questionnaire.py`); 152 tests pass. |

**Found on these sets and fixed (disclosed):** the first follow-up run resolved 8 of 9 and got 4 of 9 fully right. The fixes were "have one" as a pointing-back phrase, the parent-chunk pin for sub-questions, and the Recommended Documents rule. The first evidence run got 9 of 10: a sub-question whose text doesn't name its topic was called a mismatch. The parent context and the "on topic, nothing found = has gaps" rule fixed it. The after-fix numbers above are therefore not held-out results. The main eval was re-run after the prompt rule.

**Known gaps:**
- A question about a Wake Tech document that is excluded from the index (the business continuity plan, ADR 0004) gets "no project evidence".
- A points question about a sub-question can come back with the parent question's total. The workspace shows the right points, because they come from the parsed options.
- The pre-check judges topic and recommended documents. It doesn't count items or check thresholds inside a log.

