# ADR 0004: v1 ingest, chunking, citations and evaluation

Status: Accepted

## Context

- Discovery (ADR 0003, `data/reports/discovery-report.md`) found the real corpus: GBI's NC 2021 Technical Reference Manual as 76 Markdown docs (219 questions) and 23 Wake Tech evidence docs. All of them have YAML headers. There are no PDFs.
- v0 reads only `data/raw/*.pdf` and cuts fixed 800-character windows that cite `[file.pdf p.N]`. It can't read this corpus, and it throws away the metadata the data guide says to keep.
- The embedding model (`bge-small-en-v1.5`) reads at most 512 tokens per chunk, about 2,000 characters. Text past that is not embedded.
- Ollama's default context is 4,096 tokens and it silently truncates longer prompts.
- We present a measured prototype in 24 hours. GBI gave 16 test questions with known answers and source docs.

## Decision

### Corpus

- **Source of truth:** the catalog's canonical rows under `data/sorted/nc/`. That's the 76 manual docs and 22 Wake Tech docs.
- **Excluded:** READMEs, manifests and the business continuity plan (criterion 1.1.3.2). The plan is 20% of all text and supports one credit, so it would crowd the top-k.
- **New corpus means a new index:** `data/raw/*.pdf` is no longer read. `ingest.load_pdf` and `chunk_text` stay, because `naive` uses `chunk_text`.

### Two pipeline configs, same corpus, same embeddings, same LLM

| | `naive` (baseline) | `v1` |
|---|---|---|
| Chunking | 800-char windows, 150 overlap, over the raw file text | Structure-aware (below) |
| Metadata per chunk | source file, page marker if any | Every header field (below) |
| Retrieval | cosine top-5 | cosine top-40 candidates, boosted, then top-5 |
| Prompt | v0 rules | v0 rules plus glossary, caveat rule and date rule |
| Chroma collection | `gbi_naive` | `gbi_v1` |

`PIPELINE` in `.env` picks the config for the app and CLI. The default is `v1`.

### v1 chunking

- **Parse the YAML header first.** Copy these fields onto every chunk:
  - from the header: `title`, `green_globes_criterion`, `assessment_area`, `document_category`, `document_type`, `document_date`, `author_organization`, `source_files`, `source_pages`, `extraction`, `notes`, `points_available`
  - added by ingest: `collection` (`nc2021-criteria` or `wake-tech-evidence`), `program=NC`, `program_version=2021`
- **Criteria docs:**
  - One chunk per `###` question, with its guidance and scoring.
  - The text before the first question becomes one chunk per `##` section. These are the credit group's question list, its "Wake Tech project examples" and its intro.
  - The question number, question text and points go into metadata for the UI picker.
- **Evidence docs, plus the two manual docs that have no `###`:**
  - Split on `##` headings, then on `<!-- page N -->` markers.
  - Each chunk keeps the page it starts on.
- **Size cap: about 2,000 characters**, which is what the embedder can read.
  - An oversized piece is split at `####`, then at blank lines.
  - **A table is never split.** A table bigger than the cap becomes one chunk on its own.
- **Prefix:** every chunk starts with its title, criterion, area and section, so it makes sense on its own and the prefix is embedded too.
- **Heading-only pieces are dropped.** This was added after the eval runs, when a unit test found 4 chunks that held only a heading. The results note that it wasn't re-measured.

### Citations

- **Label:** `[<first source file> <location>]`, where location is:
  - `p.N` for evidence chunks with a page marker
  - `pp.A-B` from `source_pages` for manual chunks, plus `§<question>` (for example `[Green_Globes_..._Manual.pdf pp.A-B §2.2.1.5]`)
  - nothing when neither is known
- **Parsing:** `LABEL_RE` matches labels ending in any file extension with an optional location. Answers are checked against the retrieved labels.
- **Amendment (made during implementation, before the eval runs):** in `v1` the model doesn't write labels. Each source is numbered `[S1]`, `[S2]` in the prompt, the model cites those, and `generate.render_citations` replaces them with the real labels above. Why: when asked to copy full labels, the 7B model copied the prompt's example label into unrelated answers, mis-copied long file names, and invented page ranges. `naive` keeps the v0 behavior, with the model writing labels itself.

### Retrieval boosts (v1)

- **Final score** = cosine + boosts. Nothing is ever filtered out.
- **The question names a number** like `2.2.1.5`:
  - chunks for that exact question get +0.15
  - chunks in the same credit group or criterion prefix get +0.08
  - chunks with that criterion are fetched by metadata, so they're in the candidate pool even when similarity alone would miss them
- **The question names an area,** or the guide's routing terms (EPD/HPD/waste go to Materials; VOC, ventilation and lighting go to Indoor Environment): that area gets +0.03.
- **UI criterion picker:** the picked question gets +0.25 and its credit group +0.10.
- The weights were set before the eval runs. They weren't tuned on the 16 test questions, to avoid fitting the test set. Any change is reported in the results.

### Dates and caveats

- **Each source in the prompt shows its `document_date`.** The rule: "If sources disagree, answer with the newest and mention the older figure and its date." This sits in the prompt, not in retrieval: we can't detect disagreement cheaply at retrieval time.
- **Caveats:** a chunk carries a `caveat` when:
  - its `extraction` says it was transcribed, or
  - its `notes` mention validity, expiry or a conflict, or
  - its own text notes a conflict
- **The caveat is shown under the source in the prompt.** The rule: "If a source you use has a CAVEAT, say so in one sentence."
- **The app shows the caveats of the cited chunks as warnings.**
- The data guide's glossary goes in the v1 system prompt.

### Context budget

- `LLM_NUM_CTX=8192` is passed on every call.
- Before calling Ollama, `generate` estimates prompt tokens conservatively (characters ÷ 3). It drops the lowest-ranked chunks until system prompt + chunks + question fit in `num_ctx − 1024` (the 1,024 is room for the answer).
- The eval records Ollama's real `prompt_eval_count` per question and reports the maximum.

### Evaluation

- **Questions:** `data/eval/gbi_questions.jsonl` (gitignored). It holds the 16 GBI questions with expected answers and expected source docs (report section 11), plus 4 out-of-scope questions written by us that the corpus can't answer.
- **Harness:** `uv run python -m gbi_rag.eval --config {naive,v1}` writes `data/eval/runs/<config>-<timestamp>/`. That folder holds the retrieved chunks, answer, citations, latency and prompt tokens per question, plus the metrics.
- **Automatic metrics:**
  - hit@5: an expected source doc is among the top 5
  - median and p90 latency
  - maximum prompt tokens
- **Human-style grading:** the implementing agent reads every answer against the expected answer and the retrieved chunks, and writes `grades.csv`:
  - correctness: 0, 1 or 2
  - citation_ok, caveat_ok (Q10–Q12) and abstain_ok (out-of-scope)
  - a one-line reason

  An LLM judge isn't used: with 40 answers, reading them is faster and more trustworthy than tuning a judge. A team member should spot-check the grades.
- `uv run python -m gbi_rag.eval report` turns the runs and grades into `data/eval/results.md` and a bar chart PNG.

## Consequences

- The index must be rebuilt: `uv run python -m gbi_rag.index --config all`. `data/raw/` PDFs are no longer used.
- Every chunk carries enough metadata to filter, boost, cite and warn. The same metadata drives the UI picker.
- With 16 test questions, the eval measures the prototype; it doesn't prove it. One question changes hit@5 by about 6 points.
- Adds `matplotlib` as a dev dependency, for the eval chart only.
