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
   │  ingest.chunk_v1      (or chunk_naive)          │  retrieve.retrieve      (cosine top-40 + metadata fetch,
   ▼                                                 ▼                          boosts, then top-5)
chunks {id, text, page, question, header fields,  top-5 chunks + scores
        caveat, ...}                                 │  generate.fit_to_context (drop chunks until it fits)
   │  index.embed_documents                          │  generate.build_prompt_v1 ([S1] label, date, CAVEAT)
   ▼                                                 ▼
vectors                                           grounded prompt
   │  index.build_index                              │  generate._generate_ollama (local Qwen 2.5, num_ctx 8192)
   ▼                                                 ▼
chroma_db/ (gbi_v1, gbi_naive) ──────────────►    answer with [S#] → generate.render_citations → real labels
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

### 1. Load the corpus → `ingest.load_corpus`

The index reads the discovery catalog, not a folder of PDFs. It keeps the catalog rows that are canonical (not a duplicate or older version), live under `nc/`, are Markdown, and are real documents. That gives 98 docs: the 76 NC 2021 Technical Reference Manual docs (one per credit group) and 22 Wake Tech project evidence docs. Each doc's YAML header is parsed with the same `parse_front_matter` discovery uses.

**Why excluded:** READMEs and manifests describe the bundle, not Green Globes. The business continuity plan (criterion 1.1.3.2) is about 20% of all corpus text but supports one credit, so its chunks would crowd the top 5 for unrelated questions.

### 2. Chunk → `ingest.chunk_v1` (and `ingest.chunk_naive` for the baseline)

- **Manual (criteria) docs:** one chunk per `###` question, holding its guidance and scoring. The text before the first question becomes one chunk per `##` section: the credit group's question list, its Wake Tech examples and its intro. The question number, question text (from the group's question list) and max points (parsed from `max N` or `(N points)` in the scoring text) go into metadata.
- **Evidence docs:** split on `##` headings, then at `<!-- page N -->` markers. Each chunk keeps the page it starts on, for citations.
- **Size cap 2,000 characters.** That's about what `bge-small` reads (512 tokens); text past that isn't embedded, so a longer chunk would be retrieved on its first half only. An oversized piece is split at `####`, then at blank lines (`ingest.pack`).
- **A table is never split.** A tracking log's rows only make sense with their header row, so `ingest._blocks` keeps consecutive table rows together and `pack` never cuts one, even when the table alone is over the cap.
- **Every chunk starts with a prefix** `title | Criterion X (Area) | section`. The prefix is embedded too, so "VOC" or "6.2.1" in a question matches even when the chunk body doesn't repeat them, and the model sees which doc a chunk is from.
- **Every header field is copied onto every chunk** (criterion, area, document date, source files and pages, extraction, notes, points), plus `collection` (`nc2021-criteria` or `wake-tech-evidence`), `program=NC` and `program_version=2021`. Retrieval boosts, citations, caveats and the UI picker all read this metadata.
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

### 5. Embed the question → `retrieve.embed_query`

The question is embedded with the same model, but first prefixed with `Represent this sentence for searching relevant passages: `.

**Why the query prefix:** bge models were trained with this instruction on the *question* side, so short questions land closer to the passages that answer them. It goes on queries **only**.

### 6. Retrieve with boosts → `retrieve.retrieve`

- **naive:** Chroma's cosine top 5, nothing else.
- **v1:**
  1. Take the 40 nearest chunks (`CANDIDATES`).
  2. If the question names a criterion or question number (`2.2.1.5`, `1.3.1A.1`), or a question is picked in the UI, also fetch that criterion's chunks by metadata, so they're candidates even if similarity alone would miss them.
  3. Score each candidate: cosine similarity plus a **boost** (`retrieve.boost`), then take the top 5.

| Boost | When |
|---|---|
| +0.15 | chunk is the question or criterion the question names |
| +0.08 | same credit group, or a parent/sub-criterion |
| +0.03 | question names the chunk's assessment area, or a routing term from the data guide (EPD/HPD/waste → Materials; VOC/ventilation/lighting → Indoor Environment) |
| +0.25 | chunk is the question picked in the UI |
| +0.10 | chunk is in the picked question's credit group |

**Why boost, not filter:** a filter that is wrong (a mis-parsed number, a question that spans two areas) silently removes the answer. A boost only reorders, so a strong similarity match still wins. Relevant chunks score about 0.75–0.85 cosine, so +0.15 moves a named question's chunks to the top without pulling in unrelated ones. The weights were set before the eval and not tuned on the test questions.

**Why numbers are matched by regex:** embeddings are weak at exact identifiers; `2.2.1.5` and `2.2.1.4` look almost the same to them. The metadata knows the exact number.

### 7. Build the grounded prompt → `generate.system_prompt_v1`, `generate.build_prompt_v1`

Each chunk goes into the prompt as a numbered source:

```
[S2] [<file> pp.A-B §6.2.1.1]
Date: 2021-… | From: GBI NC 2021 Technical Reference Manual
CAVEAT: … (only if the chunk has one)
Text:
…
```

The v1 system prompt keeps the v0 rules (use only the sources, cite every claim, exact refusal) and adds: a Wake Tech question needs Wake Tech evidence; if a source has a CAVEAT, say so in a "Caveat:" sentence; if sources disagree, answer with the newest by date and mention the older figure. The GBI glossary is appended when `data/reference/glossary.txt` exists. It's kept outside the code because it names project firms from the NDA docs.

**Why `[S2]` instead of the real label:** at first the prompt asked the model to copy labels like `[Green_Globes_..._Manual.pdf pp.A-B §2.2.1.5]`. The 7B model copied the example label from the prompt into unrelated answers, mis-copied long file names, wrapped labels as `[Source: …]`, and invented page ranges like `p.1-100`. Short source numbers are easy for it to copy correctly, and `generate.render_citations` swaps each `[S2]` for the real label after the answer comes back. An unknown number stays as `[S9]`, so a bad citation is visible, not hidden.

**Labels:** `[file p.N]` for evidence chunks with a page marker; `[file pp.A-B §question]` for manual chunks (the manual's page span from `source_pages` plus the question number); just `[file]` when neither is known. `generate.LABEL_RE` parses all of these back out of answers, and `cited_labels` expands `p.3-5` into pages but won't expand a range over 20 pages.

**Why the exact refusal string:** `I couldn't find that in the GBI documents.` A fixed string is easy to detect in code and tells the user plainly that the documents don't cover the question. If retrieval returns nothing, `generate` returns it without calling the model. The prompt also says not to append it to an answer it already gave, which the 7B model otherwise sometimes does.

### 8. Fit the context and generate → `generate.fit_to_context`, `generate.generate_full`, `generate.ask`

Ollama's default context is 4,096 tokens, and it **silently truncates** a longer prompt, usually cutting the sources. So `num_ctx=8192` is passed on every call, and before calling, `fit_to_context` estimates the prompt at 1 token per 3 characters (conservative for tables and numbers) and drops the lowest-ranked chunks until system prompt + sources + question fit in 8,192 − 1,024 (`ANSWER_RESERVE`, room for the answer). Ollama's real `prompt_eval_count` is recorded; in the eval the largest v1 prompt was 3,472 tokens, so nothing was dropped.

The prompt goes to Ollama through the `ollama` Python package with `temperature=0.1`. `generate` branches on `LLM_PROVIDER`; only `ollama` exists.

**Why a local quantized model (Qwen 2.5 7B Instruct, Q4_K_M):** see [ADR 0002](adr/0002-local-llm.md). Free, private (NDA text never leaves the machine), and good enough, because in RAG the model only has to read about 1,500 words of retrieved text and summarize it with citations.

### 9. Show it → `app/streamlit_app.py`

- **Free chat** works with nothing picked.
- **The sidebar's criterion picker** (area → credit group → question) is built by `retrieve.criteria_questions` from the criteria chunks' metadata, so it always matches the index. Picking a question shows its text and max points and passes `focus` to `ask`, which applies the +0.25/+0.10 boosts.
- **Caveats of the cited chunks** are shown as yellow warnings under the answer, whether or not the model mentioned them. The prompt rule is followed only about two times in three, so the app doesn't rely on it.

## Evaluation → `gbi_rag.eval`

`uv run python -m gbi_rag.eval --config {naive,v1}` asks the 16 GBI test questions plus 4 out-of-scope questions and records the retrieved chunks, answer, citations, latency and prompt tokens. hit@5 (an expected doc in the top 5) and latency are computed automatically. Answer correctness, citation support, caveat flagging and abstention are graded by a person reading each answer into `data/eval/grades.csv`; with 40 answers that's faster and more trustworthy than tuning an LLM judge. `eval report` turns the runs and grades into `data/eval/results.md` and a bar chart. All of it stays in `data/eval/`, because the questions and answers quote NDA text. How to run it: [setup.md](setup.md#evaluation).

## Known issues

From the v1 eval (details in `data/eval/results.md`):

- **Invented caveats.** The 7B model adds a "Caveat:" sentence to about a third of answers whose sources have no CAVEAT line. Next step: allow the sentence only when a cited source has one, and strip it otherwise.
- **Partial numeric answers.** Answers give the first figure and drop totals or second figures.
- **One doc can fill the top 5.** A question that needs two docs (a log and a later deck) gets five chunks of the log. Next step: cap chunks per doc.
- **Credit-group totals live in the group's intro chunk**, which question chunks outrank, so "how many points is 6.2.1 worth" gets one question's points. Next step: put the group total in every question chunk's prefix.
- **Out-of-scope questions answered from nearby content** (an Existing Buildings question answered with NC figures). Next step: refuse in code when a Wake Tech question retrieves no Wake Tech evidence.
- **Refusal plus citations.** The model sometimes declines and then appends citations; the eval's exact-match refusal check misses these.

## Knobs to tune later

| Knob | Where | What it affects |
|---|---|---|
| Boost weights | `retrieve.BOOST_*` | How strongly named numbers, areas and the picked question reorder results |
| `CANDIDATES` | `.env` | How many nearest chunks are re-scored (v1) |
| `TOP_K` | `.env` | Recall vs prompt noise |
| `MAX_CHUNK_CHARS` | `ingest.py` | v1 chunk size cap (keep ≤ what the embedder reads) |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `.env` | naive baseline only. Requires rebuilding the index |
| `EMBED_MODEL` (e.g. `bge-base-en-v1.5`) | `.env` | Retrieval quality vs speed. Requires rebuilding the index |
| Per-doc cap in the top k | `retrieve.retrieve` (not built) | Multi-doc questions |
| Re-ranking (cross-encoder over the candidates) | new step after retrieve | Better ordering of the top k |
| Prompt rules | `generate.V1_RULES` | Caveat and refusal reliability |
| `LLM_MODEL` (3B vs 7B, other models) | `.env` | Answer quality vs speed and RAM |
| `LLM_NUM_CTX`, `ANSWER_RESERVE` | `.env` | How much text fits in the prompt |
| Eval set | `data/eval/gbi_questions.jsonl` | 20 questions; one question moves a rate by about 6 points |
