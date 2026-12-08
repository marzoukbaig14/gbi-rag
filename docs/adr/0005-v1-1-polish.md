# ADR 0005: v1.1 text cleanup, hybrid search, structured answers and UI

Status: Accepted

## Context

- The v1 eval (ADR 0004, `data/eval/results.md`) found these problems:
  - invented caveats
  - partial numeric answers
  - one document filling the top 5
  - credit-group totals missing from question chunks
  - out-of-scope questions answered from nearby content
  - repeated, long citations
- The manual's headings were extracted from PDFs with overlapping text layers. They read like `P Performance erformance`: the fragments `a` and `c` around the full token `b`, where `a + c == b`. About 390 such triples are in the corpus, plus partial forms such as `LLevel`, `90..1-2010`, `,,` and `ENERG ENERGY`.
- We present tomorrow. The UI has to be clear to someone seeing it for the first time.

## Decision

### Text cleanup at ingest (`gbi_rag/textfix.py`)

- **Code rules only; no LLM rewrites source text.** Rules are applied in this order:
  1. **Doubled punctuation:** `,,` becomes `,`, and `..` between two digits becomes `.`.
  2. **Doubled leading capital:** `LLevel` becomes `Level`, only when two identical capitals are followed by a lowercase letter. If the rest of the word follows as an echo (`LLevel evel`), the echo goes too.
  3. **Full triple:** `a b c` with `a + c == b` becomes `b`. Whitespace between the tokens may include newlines.
  4. **Triple with one missing punctuation mark:** `a + x + c == b`, where `x` is a single non-alphanumeric character. For example `90 90.1-2010 1-2010` becomes `90.1-2010`.
  5. **Pairs:**
     - Uppercase prefix: `MANA MANAGEMENT` becomes `MANAGEMENT`. Both tokens must be all capital letters, and the prefix must be 4 or more letters, so short real words like `USA USAGE` are left alone.
     - A word followed by itself minus its first letter (`Location ocation`), or with its last letter doubled (`Inde Indexx`).
     - A word repeated with doubled trailing punctuation (`Program Program’’s`).
- **Guard:** a triple whose `a` and `c` are both common English words, like `in inside side`, is left alone. Exactly repeated words (`the the`) never match any rule.
- **Where it applies:** to the bodies of `v1` corpus docs before chunking, and to docs shown with "Open doc". `naive` stays raw because it is the v0 baseline.
- **Report:** `python -m gbi_rag.textfix` reports how many fixes it applied and the suspicious patterns that remain. On the current corpus: 487 fixes, and 26 suspicious patterns left, mostly three-layer overlaps that no two-layer rule can undo safely. They are left as they are.

### Chunks

- **Group totals in question chunks.** Each question chunk's prefix includes the credit group's total points from the header: `... | 6.2.1.1 | credit group 6.2.1 total: N points`.
- **Linked project docs.** The manual's "Wake Tech project examples" section is parsed into metadata on the group's chunks:
  - `linked_docs`: converted doc file names
  - `linked_missing`: files not converted yet

  The app uses them for "Real project example".
- **`sorted_path`** is stored so the app can open the full doc.

### Retrieval (v1)

- **Hybrid search (`HYBRID`, off by default, see "Defaults chosen").** A hand-rolled BM25 (k1 1.5, b 0.75) runs over all v1 chunk texts.
  - The tokenizer keeps dotted numbers like `6.2.1` as one token.
  - It is built once per process from the collection.
  - The top 40 dense and top 40 BM25 results are merged with reciprocal rank fusion (k = 60). The fused score is scaled so that rank 1 in both lists is 1.0, then rescaled onto the candidate pool's span of cosine scores, so the ADR 0004 boost weights keep their meaning.
- **Boosts on top, unchanged from ADR 0004.** The final score is the fused score (or cosine, with `HYBRID=false`) plus the boost.
- **Per-document cap.** At most `MAX_PER_DOC=3` of the top k come from one document. If too few documents remain, the cap is relaxed to fill k. Chunks of the question the user names or picks are exempt: otherwise generic chunks of the same doc (intro, criteria text) can fill its slots and push out the one chunk that was asked for.
- **Path filter.** When the focused or named question has a path letter (`3.1.1B.1` is Path B of 3.1.1), chunks of a different path in the same credit group are dropped, unless nothing else is left.

### Answers

- **New system prompt.** It says:
  - answer only from the numbered sources, NC 2021 only
  - lead with the answer in 1 to 3 sentences, then details
  - cite with `[n]`
  - quote numbers exactly as written
  - if the sources don't answer it, say so

  It has two worked examples, one answerable and one not. Both are invented and not drawn from the test questions.
- **Structured output (`STRUCTURED=true`).** Ollama's `format` takes a JSON schema with these fields:
  - `answerable`: boolean
  - `answer`: string, with `[n]` markers in the text
  - `citations`: list of integers
  - `caveats`: list of `{text, source}`

  If the JSON doesn't parse, the call is retried once, then falls back to plain text.
- **Validation in code:**
  - `answerable=false` → "That isn't in the documents we have." plus the closest sources we do have.
  - Citations outside the retrieved set are dropped.
  - A caveat is kept only if its `source` is a retrieved chunk whose metadata `caveat` is non-empty. The model can't invent caveats.
  - If no valid citation remains, the answer is replaced by "I couldn't support an answer with the sources found." plus the sources.
- **Plain-text mode** gets the same validation from the text: `[n]` markers are parsed, and a `Caveat:` sentence survives only if a cited source has a caveat. A leading "not in the sources" sentence counts as a refusal.
- **Code refusal for project questions.** It applies when the question is about the project (Wake Tech, WTCC, "the project", "our project") and no Wake Tech evidence chunk in the top k has cosine of at least `EVIDENCE_MIN_COSINE` (0.6). In that case the model isn't called. The answer says the documents have no project evidence for it and lists the manual sources found. The threshold is calibrated on our dev questions only.
- **A project answer must cite project evidence.** If the model answers a project question but cites only manual sources, the answer is replaced by the not-found message.
- **Citations.** Markers are renumbered `[1]`, `[2]`, ... by first appearance, and each source is listed once. A repeated marker in the same sentence, or right after the same marker, is removed.
- **Temperature 0** everywhere (`LLM_TEMPERATURE` default). Ollama is still not fully deterministic at temperature 0: two runs of the same config changed the wording of 3 to 7 of 20 answers and the graded outcome of 0 or 1.

### App

- **Free chat is the default**, labeled "Ask anything about Green Globes NC 2021". A mode line at the top shows free chat or the focused question. The picker sits in a sidebar section "Focus on a question (optional)".
- **Sources:**
  - Manual sources read `NC 2021 Manual · <question> · <area>`.
  - Wake Tech sources show the title, the date and `p.N` when known.
  - Each source has a 2 to 3 line snippet with the most overlap with the answer, the full chunk in an expander, and an "Open doc" button that renders the full cleaned Markdown doc.
- **Real project example:** for the focused question, or for an answer citing a single manual question, the app lists the linked Wake Tech docs with open buttons. Linked files that aren't converted yet are listed as "not available yet".
- **Debug toggle** (sidebar) shows retrieval scores.
- **Example questions:** 5 clickable example questions on the start screen, written by us and not from the test set.
- **Warm-up and streaming:** the model is warmed up on start. Answers stream in plain-text mode; JSON mode shows a spinner.

### Evaluation

- **Variants.** Each names its settings explicitly, so a run doesn't depend on `.env`:
  - `naive`
  - `v1.1` (the default: `HYBRID=false`, `STRUCTURED=true`)
  - `v1.1-nostruct` (`STRUCTURED=false`)
  - `v1.1+hybrid` (`HYBRID=true`)
  - `v1.1+hybrid-nostruct` (both)

  The ADR 0004 `v1` run is kept for comparison as `v1.0`.
- **New metric:** answer length in words, without citation markers.
- **caveat_ok** counts a caveat in the answer or in the app's warnings.
- **Tuning** (prompt wording, the evidence threshold) uses our own dev questions in `data/eval/dev_questions.jsonl`, listed in the results. It never uses the test questions.
- **Defaults:** keep whichever setting of structured and hybrid scores better on the test set. The result is recorded below.

### Defaults chosen

Results are in `data/eval/results.md` (not committed: it quotes NDA text). On the 16 test questions plus 4 out-of-scope ones:

- **`STRUCTURED=true` (JSON answers).** With the default retrieval it beats plain text on correctness, 13 vs 12 of 16 fully right (mean 1.81 vs 1.75). Both declined 3 of 4 out-of-scope questions. With hybrid on, JSON also beats plain text (10 vs 9 fully right). JSON also gives code a clean `answerable` flag and caveat sources to check.
- **`HYBRID=false` (embeddings + boosts, no BM25).** Hybrid scored lower: 10 vs 13 fully right, mean correctness 1.56 vs 1.81. Both declined 3 of 4 out-of-scope questions, and hit@5 was 100% either way.
  - The clearest loss was a question where BM25 pushed other chunks of the same credit group above the one chunk that held the answer, so the model declined.
  - What hybrid was meant to fix, exact strings like a credit group number with its point total, is already fixed by copying the group total into every question chunk. That question is right in every v1.1 config.
  - BM25 stays in the code as `HYBRID=true`. It may pay off with a larger corpus or a re-ranker.
- **Caveat:** with 16 questions, 3 questions is a 19-point swing. That is larger than the run-to-run noise measured above, but not by a wide margin.
- **Fixed after the first graded run:** the plain-text parser cut a `Caveat:` sentence at the dot in a section number such as `1.3.8`, emptied an answer written entirely as a caveat, and didn't recognize `[1, CAVEAT]`. These were fixed with regression tests, and all four v1.1 configs were re-run on the fixed code.
- **Fixed after the re-run, found on a demo example:** the per-document cap could drop the chunk of the question the user named (the exemption above). It changed the top 5 of one eval question, and only without hybrid, so the two non-hybrid configs were re-run and re-graded.
- No prompt or threshold change was made after seeing test answers.

## Consequences

- The v1 index must be rebuilt (`uv run python -m gbi_rag.index --config v1`).
- The answer path is now: retrieve → maybe code refusal → LLM (JSON or text) → validate → render. It is longer than v1, but every rule that matters (citations, caveats, refusals) is enforced in code, not only asked for in the prompt.
- With `HYBRID=true`, the BM25 index is held in memory (about 1,000 chunks; built in well under a second).
