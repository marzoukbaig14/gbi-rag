# How it works

A plain-English walkthrough of the gbi-rag pipeline for someone who knows Python but is new to RAG.

## The idea in one paragraph

A language model on its own doesn't know what's in GBI's documents, and if you ask it anyway it will make something up. **Retrieval-augmented generation (RAG)** fixes this in two halves. Ahead of time, we cut the documents into small pieces and store them in a searchable index (**indexing**). When someone asks a question, we find the few pieces most related to it and hand them to the model with the instruction "answer only from these, and cite them" (**querying**). The model's job shrinks from *knowing* the answer to *reading and summarizing* a page or two of text, which is why a small local model is enough.

```
Indexing (run once, or when docs change)          Querying (every question)

data/catalog.csv + data/sorted/nc/*.md            question (+ optional picked criterion)
   │  ingest.load_corpus   (canonical NC docs)       │  retrieve.embed_query   (adds bge query prefix)
   ▼                                                 ▼
docs {header, body}                               query vector
   │  textfix.clean, ingest.chunk_v1 (or naive)      │  retrieve.retrieve      (embeddings top-40 + BM25 top-40 +
   ▼                                                 ▼                          metadata fetch, RRF, boosts, cap, top-5)
chunks {id, text, page, question, header fields,  top-5 chunks + scores
        caveat, ...}                                 │  generate.fit_to_context (drop chunks until it fits)
   │  index.embed_documents                          │  generate.build_prompt_v1 ([1] label, date, CAVEAT)
   ▼                                                 ▼
vectors                                           grounded prompt
   │  index.build_index                              │  generate._generate_ollama (local Qwen 2.5, num_ctx 8192)
   ▼                                                 ▼
chroma_db/ (gbi_v1, gbi_naive) ──────────────►    JSON reply → generate.finalize (check citations, caveats) → [1], [2]
```

`generate.ask(question, pipeline=..., focus=...)` runs the whole query half and returns the answer, the sources, the cited labels, the caveats of the cited chunks, prompt tokens and latency. The CLI (`python -m gbi_rag.generate`), the Streamlit app, the eval harness and the smoke test all call it.

There are two pipeline configs over the same corpus, embeddings and LLM (decision record: [ADR 0004](adr/0004-v1-ingest-and-eval.md)). **`v1`** is the real one. **`naive`** is the v0 approach (fixed 800-character windows, plain top-5, the v0 prompt) kept as a baseline, so the eval can show what the structure-aware pieces buy. `PIPELINE` in `.env` picks one; each has its own Chroma collection.

## Before indexing: document discovery

Command: `uv run python -m gbi_rag.discovery` (decision record: [ADR 0003](adr/0003-discovery-pipeline.md))

When GBI sends a new batch of zipped documents, discovery tells us what we have before anything is indexed. It reads `data/incoming/`. It writes `data/extracted/` (the unzipped originals), `data/sorted/` (renamed copies), `data/catalog.csv` (one row per file) and `data/reports/discovery-stats.md`. All of it is gitignored NDA material.

```
data/incoming/*.zip
   │  unpack.extract_all     nested zips extracted in place; junk and unsafe paths skipped
   ▼
data/extracted/
   │  extract.extract        text, page count, YAML header, title/date/version, quality
   ▼
inventory rows
   │  dedup.find_duplicates  exact (sha256), near (versions), series (dated)
   │  tag.tag_document       local Qwen, JSON schema, cached by sha256
   │  apply_effective        corrections.csv > GBI header > Qwen
   ▼
data/catalog.csv, data/sorted/<program>/<doc_type>/, data/reports/discovery-stats.md
```

**Why a path guard runs first (`guard.check_paths`):** on our Macs, `~/Desktop` and `~/Documents` are symlinked into OneDrive. A folder can look local and still be synced to the cloud. The guard resolves every path through its symlinks and stops if any resolves into OneDrive or CloudStorage, or outside the repo.

**Why GBI's YAML header beats the LLM:** GBI's data guide says each document's header (`green_globes_criterion`, `assessment_area`, `document_date`, …) is authoritative. Qwen fills in what the header doesn't say (doc type, relevance, a summary) and covers files without a header. If Qwen gets something wrong, add a row to `data/corrections.csv` (`sha256,field,value,reason`). The pipeline applies it on every run and records it in the catalog's `corrected` column, so a rerun never undoes a fix.

**Why text overlap alone isn't a duplicate:** two EPDs from the same manufacturer share about 60% of their word sequences, because they come from one template, but they cover different products. So a near-duplicate needs either near-identical text (5-gram Jaccard ≥ 0.9) or a very similar title *plus* heavy overlap. Titles keep product numbers, so "ProMar 200" and "ProMar 400" stay apart. Documents with the same title but different dates and different text, like monthly update decks, are a **series**. A series is kept, not archived: the data guide says each one is correct for its date.

**Why the newest copy is picked only by reliable dates:** a date found anywhere in the text is often a date the document *mentions*, not when it was written. Only header and file-metadata dates are used to pick the newest copy. Ties go to the copy from the largest bundle (the combined zip).

**Why tags are cached by sha256:** a Qwen call takes about 5–10 seconds. Identical files are tagged once, and a rerun only tags new or changed files. Changing the prompt bumps `tag.PROMPT_VERSION`, which invalidates the cache. Use `--skip-tagging` to rebuild the catalog and the sorted folder from the cache alone.

## Indexing half

Command: `uv run python -m gbi_rag.index` (both configs; `--config v1` or `--config naive` for one)

### 1. Load the corpus and repair the text → `ingest.load_corpus`, `textfix.clean`

The index reads the discovery catalog, not a folder of PDFs. It keeps the catalog rows that are canonical (not a duplicate or older version), live under `nc/`, are Markdown, and are real documents. That gives 98 docs: the 76 NC 2021 Technical Reference Manual docs (one per credit group) and 22 Wake Tech project evidence docs. Each doc's YAML header is parsed with the same `parse_front_matter` discovery uses.

**Repairing overlapping text layers (`textfix`, [ADR 0005](adr/0005-v1-1-polish.md)):** the manual's PDF headings were extracted twice, slightly offset, so "Performance" reads `P Performance erformance`: fragments *a* and *c* around the full word *b*, with *a* + *c* = *b*. `textfix.fix_garbled` keeps *b*. It also repairs a few partial forms that real text never has: `LLevel evel`, `Inde Indexx`, `90..1-2010`, `,,`, `MANA MANAGEMENT`. It runs only on v1 doc bodies (naive stays raw, as the baseline) and on documents shown with "Open doc". On the corpus it makes 487 fixes and leaves 26 suspicious patterns it can't repair safely (three-layer overlaps like `HV HVA AC`); `python -m gbi_rag.textfix` lists them.

**Why code rules and not the LLM:** these are GBI's official criteria. An LLM asked to "clean up" text can change a number or a word, and nobody would notice. Each rule needs an echo (a word repeated as its own fragments) that real prose doesn't produce, and the tests include real text that must not change: repeated words (`the the`), `in inside side`, and normal acronyms.

**Why excluded:** READMEs and manifests describe the bundle, not Green Globes. The business continuity plan (criterion 1.1.3.2) is about 20% of all corpus text but supports one credit, so its chunks would crowd the top 5 for unrelated questions.

### 2. Chunk → `ingest.chunk_v1` (and `ingest.chunk_naive` for the baseline)

- **Manual (criteria) docs:** one chunk per `###` question, holding its guidance and scoring. The text before the first question becomes one chunk per `##` section: the credit group's question list, its Wake Tech examples and its intro. The question number, question text (from the group's question list) and max points (parsed from `max N` or `(N points)` in the scoring text) go into metadata.
- **Evidence docs:** split on `##` headings, then at `<!-- page N -->` markers. Each chunk keeps the page it starts on, for citations.
- **Size cap 2,000 characters.** That's about what `bge-small` reads (512 tokens); text past that isn't embedded, so a longer chunk would be retrieved on its first half only. An oversized piece is split at `####`, then at blank lines (`ingest.pack`).
- **A table is never split.** A tracking log's rows only make sense with their header row, so `ingest._blocks` keeps consecutive table rows together and `pack` never cuts one, even when the table alone is over the cap.
- **Every chunk starts with a prefix** `title | Criterion X (Area) | section`. The prefix is embedded too, so "VOC" or "6.2.1" in a question matches even when the chunk body doesn't repeat them, and the model sees which doc a chunk is from.
- **Every header field is copied onto every chunk** (criterion, area, document date, source files and pages, extraction, notes, points), plus `collection` (`nc2021-criteria` or `wake-tech-evidence`), `program=NC` and `program_version=2021`. Retrieval boosts, citations, caveats and the UI picker all read this metadata.
- **Question chunks carry their credit group's total points** in the prefix (`credit group 6.2.1 total: 17 points`). Before, the total was only in the group's intro chunk, so "how many points is 6.2.1 worth" got one question's points.
- **The manual's "Wake Tech project examples" links** (converted docs, and files not converted yet) are stored on the group's chunks as `linked_docs` / `linked_missing`, for the app's "Real project example". `sorted_path` is stored too, for "Open doc".
- **Heading-only pieces are dropped.** A `##` heading followed directly by a page marker would otherwise become a chunk with no content.

The **naive** chunker cuts the raw file text (header included) into 800-character windows with 150 characters of overlap, the v0 method. It keeps only the source file and the last page marker before each window.

**Caveats (`ingest.chunk_caveat`).** A chunk carries a caveat when its header says the text was transcribed from an image, when its notes mention validity, expiry or a conflict, or when its own text notes a conflict ("Note: … whereas …"). The caveat travels with the chunk so the prompt and the app can show it.

### 3. Embed → `index.embed_documents`

An **embedding** turns text into a list of numbers (a vector, 384 numbers for our model) such that texts with similar meaning get vectors pointing in similar directions. We use `BAAI/bge-small-en-v1.5` through sentence-transformers. Vectors are **normalized** (scaled to length 1), and encoded in batches of 32 for speed.

**Why local embeddings:** the documents are under NDA. Running the embedding model on our own machine means document text is never sent to an API at index time. bge-small is also small (about 130 MB), fast on a laptop CPU, and ranks well for English retrieval.

### 4. Store → `index.build_index`

Each chunk's id, text, metadata and vector go into a **Chroma** collection (`gbi_v1` or `gbi_naive`) persisted to `chroma_db/`. The collection uses **cosine distance**. We pass `embedding_function=None` so Chroma never computes embeddings itself. Chroma metadata must be strings, numbers or booleans, so `index.chunk_metadata` flattens lists (source files are joined with `; `).

**Why rebuild from scratch:** `build_index` deletes and recreates the collection every time. For about 2,400 chunks a full rebuild takes about a minute and guarantees the index matches the current docs and code exactly. `chroma_db/` stores chunk text, so it's NDA material and gitignored.

## Query half

Command: `uv run python -m gbi_rag.generate "question"` or the Streamlit app.

**Follow-ups first (`conversation.py`, [ADR 0006](adr/0006-v2-questionnaire-workspace.md)):** retrieval only sees one message, so "what documents does this question need?" would search for "this question". When there is history and the message points back ("this", "it", "what about", "have one") without naming a number of its own, local Qwen rewrites it into a standalone search query from the last 3 turns, for example "What documents are needed for question 6.1.4.1?". The rewrite is used only to retrieve; the model answers the user's own words with the earlier turns in front of them (system, history, question, in that order). A rewrite that is empty or runs away in length is thrown away and the original message is searched. Questions about the whole questionnaire ("list all questions", "how many points in total") skip retrieval: they are answered in code from the parsed questionnaire, because top-5 search can't enumerate 212 questions.

### 5. Embed the question → `retrieve.embed_query`

The question is embedded with the same model, but first prefixed with `Represent this sentence for searching relevant passages: `.

**Why the query prefix:** bge models were trained with this instruction on the *question* side, so short questions land closer to the passages that answer them. It goes on queries **only**.

### 6. Retrieve: embeddings, boosts, cap (optional hybrid) → `retrieve.retrieve`

- **naive:** Chroma's cosine top 5, nothing else.
- **v1:**
  1. **Candidates:** the 40 nearest chunks by embedding; with `HYBRID=true` (off by default), also the 40 best by **BM25** keyword score; and, when the question names a criterion or question number or one is picked in the UI, that criterion's chunks fetched by metadata.
  2. **Score:** by default, the cosine similarity. With `HYBRID=true`, each candidate gets its rank by cosine and its rank by BM25 within the candidate pool, and the two are merged with **reciprocal rank fusion** (`1/(60 + rank)` summed). The fused score is rescaled onto the pool's span of cosine scores.
  3. **Boost:** add the metadata boost (table below). Nothing is filtered out by the boost.
  4. **Path filter:** if the focused or named question has a path letter (`3.1.1B.1` is Path B; "Path B of 3.1.1" counts too), chunks of other paths in that credit group are dropped, unless nothing else is left.
  5. **Cap:** take the top 5 with at most 3 from one document (`MAX_PER_DOC`), relaxing the cap only if too few documents are left. The chunk of the question the user named or picked is never capped out: without that, a manual doc's intro and guidance chunks could fill its 3 slots and push out the question chunk itself.

| Boost | When |
|---|---|
| +0.15 | chunk is the question or criterion the question names (and that question's own chunk is always kept in the top 5; for a sub-question written inside its parent's chunk, the parent's chunk is kept) |
| +0.08 | same credit group, or a parent/sub-criterion |
| +0.03 | question names the chunk's assessment area, or a routing term from the data guide (EPD/HPD/waste → Materials; VOC/ventilation/lighting → Indoor Environment) |
| +0.25 | chunk is the question picked in the UI |
| +0.10 | chunk is in the picked question's credit group |

**Why BM25 is there but off:** in the v1.1 eval, hybrid search answered 10 of 16 test questions fully right against 13 without it; on one question, keyword matches on the credit-group number pushed the one chunk holding the answer out of the top 5. The exact-string problem it was meant to solve (a group number with its point total) was already fixed by copying the group total into every question chunk. The reasoning below is why it may still help on a larger corpus.

**Why BM25 next to embeddings:** embeddings match meaning but are weak at exact strings. To them `6.2.1` and `6.2.2`, or "17 points" and "5 points", look almost the same. BM25 scores exact tokens, and the tokenizer keeps dotted numbers like `6.2.1` whole. BM25 is about 40 lines in `retrieve.BM25` and runs over all ~1,000 chunks in memory; no new dependency.

**Why rank fusion, and why rescale:** BM25 scores and cosine similarities are on unrelated scales, so adding them would need a tuned weight. RRF only uses ranks, so it needs no tuning. But RRF spreads the pool over roughly 0.2 to 1.0, while the boosts were sized in cosine units, where the pool spans about 0.2. Rescaling the fused score onto the pool's cosine span keeps the boost weights from ADR 0004 meaning what they did. Without the rescale, a UI-picked question with a generic question like "what does this require?" lost to unrelated chunks.

**Why a per-document cap:** a long tracking log could fill all 5 slots, so a question needing two documents (a log and a later deck) never saw the second one.

**Why boost, not filter (except paths):** a wrong filter silently removes the answer; a boost only reorders. The path filter is the exception: Path A, B and C of a credit group are alternatives, and showing Path C's requirements for a Path B question is wrong, not just noisy.

### 7. Build the grounded prompt → `generate.system_prompt_v1`, `generate.build_prompt_v1`

Chunks that would show the same label (several chunks of one log, or of one manual question) are merged into one numbered source by `generate.group_sources`, so each source appears once. Each source goes into the prompt as:

```
[2] NC 2021 Manual · 6.2.1.1 · Indoor Environment
Date: 2022-02 | From: GBI NC 2021 Technical Reference Manual
CAVEAT: … (only if the chunk has one)
Text:
…
```

The system prompt (`V1_RULES`):
- answer only from the numbered sources, for NC 2021 only
- lead with the answer in 1 to 3 sentences, then details
- cite `[n]` after each sentence, each source at most once per sentence
- quote numbers exactly and give totals when asked
- say so when the sources don't answer; a question about what Wake Tech did needs a Wake Tech source
- mention a caveat only for a source with a CAVEAT line
- newest figure first when sources disagree
- a two-part question gets both parts answered, or one part and what to ask next (v2)
- "which documents to submit" or "what proof" is answered by the manual's Recommended Documents list (v2: the 7B model otherwise refused when the list was right there)

It ends with the reply format and **two worked examples**, one answerable and one not, built on an invented question (9.9.9.1 doesn't exist) so they can't leak test answers. The glossary from `data/reference/glossary.txt` is appended when present.

**Why short numbers instead of file labels:** in v1.0 the 7B model copied the prompt's example label into unrelated answers, mis-copied long file names and invented page ranges. Numbers are easy to copy, and code turns them into labels people can read.

### 8. Generate and check the answer → `generate.generate_v1`, `generate.finalize`, `generate.ask`

1. **Code refusal first.** If the question is about the project ("Wake Tech", "WTCC", "the project") and no Wake Tech evidence chunk in the top 5 has cosine ≥ 0.6 (`EVIDENCE_MIN_COSINE`), the model isn't called. The answer is "That isn't in the documents we have. We have no Wake Tech project evidence on this." plus the closest manual sources. The threshold was set on our dev questions: a relevant evidence chunk scored 0.65, so anything higher would refuse real questions; the next check catches the rest.
2. **Structured output** (`STRUCTURED=true`). Ollama's `format` gets a JSON schema: `answerable` (bool), `answer` (text with `[n]`), `citations` (numbers), `caveats` (`{text, source}`). If the reply doesn't parse, it's retried once with a note; then the call falls back to plain text. With `STRUCTURED=false` the answer is plain text and streams in the app.
3. **`finalize` enforces the rules in code:**
   - `answerable: false` → "That isn't in the documents we have." plus the closest sources.
   - Citation numbers not in the prompt are dropped; repeated ones in a sentence are removed; the rest are renumbered `[1]`, `[2]` in order of first use.
   - A caveat survives only if its source is a retrieved chunk with caveat metadata. The model can no longer invent one. In plain-text mode, `Caveat:` sentences are checked the same way.
   - No valid citation left → "I couldn't support an answer with the sources found."
   - A project question whose answer cites no Wake Tech evidence → the project refusal from step 1.
4. **Temperature 0** everywhere, so the app and the eval give the same answer to the same question.

The token budget is as before: `num_ctx=8192` on every call, and `fit_to_context` drops the lowest-ranked chunks until the prompt fits in 8,192 − 1,024.

**Why a local quantized model (Qwen 2.5 7B Instruct, Q4_K_M):** see [ADR 0002](adr/0002-local-llm.md). Free, private (NDA text never leaves the machine), and good enough to read about 1,500 words of retrieved text and summarize it with citations.

### 9. Show it → `app/streamlit_app.py`, `present.py`

- **Two pages** (`st.navigation`): Workspace, the questionnaire (below), and Ask, the chat.
- **Free chat is the default** on Ask, labeled "Ask anything about Green Globes NC 2021". A mode line at the top says free chat or which question is focused. Five example questions (ours, not from the test set) are clickable on the start screen.
- **Focus on a question (optional)** in the sidebar: area → credit group → question, built by `retrieve.criteria_questions` from the index. The focused question's text and points appear in the mode line and its retrieval boosts apply.
- **Sources** are one compact row of links under the answer, numbered like the answer: `[1] NC 2021 Manual · 6.1.4.1 · Indoor Environment ↗`. Labels come from `present.display_label` (title · date · page for Wake Tech documents). Clicking one opens a dialog with a 2–3 line snippet (`present.snippet`, the lines sharing the most words with the answer), the source details, any caveat, and an **Open full doc** toggle that renders the whole cleaned document. No chunk text is shown in the chat itself. A refusal shows its closest sources as one "Closest sources:" line.
- **Real project example:** for the focused question, or an answer citing one manual question, one link row of the Wake Tech documents the manual links to, plus the linked files not converted yet as "not available yet".
- **Caveat warnings** come from the cited sources' metadata, not from the model.
- **Debug** (sidebar) shows the rewritten search query for follow-ups, each retrieved chunk's score breakdown, the mode (json/text/code-refusal/code-meta), latency and prompt tokens.
- The model is **warmed up** when the app starts, so the first question isn't slow.

## The workspace: a mock questionnaire → `questionnaire.py`, `workspace.py`, `app/workspace_page.py`

The Workspace page is a stand-in for GBI's online questionnaire, built only from the manual's text ([ADR 0006](adr/0006-v2-questionnaire-workspace.md)). No LLM is involved in it except the assistant panel.

- **Where the questions come from:** every `###` question and `####` sub-question in the 74 credit-group docs. Each ends with a `Scoring:` line such as `Yes = 10 (max 10); No = 0 (max 10); N/A = 0 (max 0)`, which gives the answer options, their points, and how many points the option makes *applicable*. `questionnaire.parse_scoring` reads that form, the flattened `Score Points | label | 3 | 3` tables, and falls back to the `• Yes (2 points)` bullets.
- **Paths and hidden questions:** a line "Criterion only visible if 3.1.1 is answered with "Path C: Prescriptive"" just before a heading makes that heading conditional. The option text in the condition is often cut at a line break or has different dashes, so `match_option` compares normalized text, then the path letter, then a common prefix. Sub-questions inherit their parent's visibility. **Project setup** lists every choice some condition depends on.
- **Why the parser has repairs:** the PDF-to-text conversion lost or garbled some headings (a selector question with no heading, a cross-reference turned into a heading, the same path heading twice). Each repair was found by adding up a group's parsed points and comparing with the `points_available` in its header: `uv run python -m gbi_rag.questionnaire` prints that check (68 of 74 groups match exactly; the workspace marks the rest with "parsed X of Y points").
- **Why the score works like this:** the overview doc says certification needs 35% of *applicable* points, and that N/A removes a question's points from the denominator. So a picked option earns its points and adds its `max` to the denominator; N/A has `max 0`; an unanswered visible question stays in the denominator with 0 earned (the official formula, so a half-done project scores low, honestly). Groups are capped at their header total and sections at the overview's Table 3 maximum (three sections cap their groups, and the 37 sections add up to 1,000). The rating levels are 35/55/70/85%; the 55% boundary is GBI's published level, because the manual's level table was lost in conversion. It's labeled "Estimate, not an official rating": assessors validate N/A answers and can give partial credit.
- **Projects** are plain JSON in `data/projects/` (answers, evidence results, never the uploaded files). They are never indexed, so one team's answers can't leak into another's search results.
- **Attach evidence (`evidence.py`):** upload a PDF, Word, Markdown or text file on a question and click **Check this document**. The text is extracted in memory and never saved or indexed; only the result is kept with the project. The requirements are the question's recommended documents plus the question itself. A long upload is cut into ~1,500-character pieces and only the pieces most similar to the question are sent, so the prompt fits the model's context. Local Qwen replies in a JSON schema with found/missing/unclear per requirement, a short quote and where it is. **Code then checks every quote against the upload** (case, spacing and punctuation ignored): a quote that isn't there turns its requirement into "unclear", because a 7B model will sometimes paraphrase or invent a quote. The verdict is computed in code too: "doesn't match this question" if the model says the document is about something else, "looks complete" if every requirement is found, otherwise "has gaps" (an on-topic document that shows nothing yet has gaps; calling it a mismatch would tell the user to look for a different document). A sub-question's own text can be as short as "Floors/floor coverings", so the prompt also gets the parent question, and its recommended documents if the sub-question has none. The badge shows on the question, in the question list and in the area progress, always with "Pre-check only. Not an official Green Globes assessment."
- **The Wake Tech demo project (`demo.py`):** the sidebar button builds a project from `data/reference/demo_prefill.json` (gitignored, like everything in `data/`). That file holds only the answers a Wake Tech document states plainly, each with a reason; everything else stays unanswered, because guessing would inflate the score. The option text is matched to the parsed options with the same `match_option` used for conditions, so a reworded label still resolves, and an answer that doesn't resolve is reported instead of dropped silently. Evidence is attached from the manual's own links: each Wake Tech doc a credit group links to goes on the question its file name is numbered for (or that question's first scored sub-question, or the nearest scored parent; else the group's first scored question), unchecked, with a **Check** button that runs the same pre-check as an upload. The list of what was pre-filled and why is written to `data/reports/demo-prefill.md` and summarized in ADR 0006.
- **The assistant panel** is the same pipeline as Ask, focused on the current question (the +0.25 boost). A message that says "this question" without a number is tied to the question on screen, with its text, so retrieval and the model both know what "this" is.

## Evaluation → `gbi_rag.eval`

`uv run python -m gbi_rag.eval --config {v2,naive,v1.1,v1.1-nostruct,v1.1+hybrid,v1.1+hybrid-nostruct}` (default `v2`: the v1.1 settings on the current code) asks the 16 GBI test questions plus 4 out-of-scope questions and records the retrieved chunks, answer, citations, latency and prompt tokens. hit@5 (an expected doc in the top 5), latency and answer length in words are computed automatically. Answer correctness, citation support, caveat flagging and abstention are graded by an LLM judge that reads each answer against the expected answer and the retrieved chunks, using the rubric in [ADR 0004](adr/0004-v1-ingest-and-eval.md), into `data/eval/grades.csv`. A team member should spot-check the grades. `eval report` turns the latest run of each config (and the ADR 0004 run as `v1.0`) and the grades into `data/eval/results.md` and a bar chart. Prompt wording and thresholds are tuned only on our own dev questions (`--dev`), never on the test questions. All of it stays in `data/eval/`, because the questions and answers quote NDA text. How to run it: [setup.md](setup.md#evaluation).

**v2 checks (`gbi_rag.eval_v2`).** `eval followups` replays short conversations of ours (not from the test set) where each follow-up only makes sense with the earlier turns ("What documents does it need as proof?"). A follow-up counts as *resolved* when the search query or a retrieved chunk is about the criterion it refers to; this is checked in code, so it measures the rewrite and retrieval separately from the answer, which is graded like the main eval. `eval evidence` runs Wake Tech documents through the evidence pre-check exactly as uploads (same text extraction), half against the question they belong to and half against an unrelated or *nearly* related one (the flooring log against the ceiling question). A case passes when the verdict is right; quotes that failed validation are listed, because they show how often the model paraphrases instead of quoting. The scoring math has no LLM in it, so it is tested with unit tests on an invented credit group instead of an eval.

## Known issues

See `data/eval/results.md` for the current failures and why. Structural limits:

- **Three-layer text overlaps** (`HV HVA AC`, `S ST TAND ANDARD ARD`) are left as they are; no rule repairs them without risking real text.
- **The evidence threshold can't tell relevant from nearby project evidence** (0.65 vs 0.654 on two dev questions). The "a project answer must cite project evidence" check does most of the work.
- **The 7B model still gives partial answers** to multi-part numeric questions.
- **Every rule is enforced after the call.** A model that ignores the prompt gets a refusal or "couldn't support" message rather than a wrong citation, which is safer but can hide a right answer.

## Knobs to tune later

| Knob | Where | What it affects |
|---|---|---|
| Boost weights | `retrieve.BOOST_*` | How strongly named numbers, areas and the picked question reorder results |
| `CANDIDATES` | `.env` | How many nearest chunks are re-scored (v1) |
| `TOP_K` | `.env` | Recall vs prompt noise |
| `MAX_CHUNK_CHARS` | `ingest.py` | v1 chunk size cap (keep ≤ what the embedder reads) |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `.env` | naive baseline only. Requires rebuilding the index |
| `EMBED_MODEL` (e.g. `bge-base-en-v1.5`) | `.env` | Retrieval quality vs speed. Requires rebuilding the index |
| `HYBRID`, `RRF_K` | `.env` | Keyword vs meaning matching (off by default; scored lower) |
| `MAX_PER_DOC` | `.env` | Multi-doc questions vs depth in one doc |
| `EVIDENCE_MIN_COSINE` | `.env` | How readily project questions are refused in code |
| `STRUCTURED` | `.env` | JSON with validation vs streamed plain text |
| Re-ranking (cross-encoder over the candidates) | new step after retrieve | Better ordering of the top k |
| Prompt rules and examples | `generate.V1_RULES`, `JSON_FORMAT`, `PLAIN_FORMAT` | Answer style, refusals |
| `LLM_MODEL` (3B vs 7B, other models) | `.env` | Answer quality vs speed and RAM |
| `LLM_NUM_CTX`, `ANSWER_RESERVE` | `.env` | How much text fits in the prompt |
| Eval set | `data/eval/gbi_questions.jsonl` | 20 questions; one question moves a rate by about 6 points |
