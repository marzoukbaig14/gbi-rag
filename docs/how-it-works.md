# How it works

A plain-English walkthrough of the gbi-rag pipeline for someone who knows Python but is new to RAG.

## The idea in one paragraph

A language model on its own doesn't know what's in GBI's documents, and if you ask it anyway it will make something up. **Retrieval-augmented generation (RAG)** fixes this in two halves. Ahead of time, we cut the documents into small pieces and store them in a searchable index (**indexing**). When someone asks a question, we find the few pieces most related to it and hand them to the model with the instruction "answer only from these, and cite them" (**querying**). The model's job shrinks from *knowing* the answer to *reading and summarizing* a page or two of text, which is why a small local model is enough.

```
Indexing (run once, or when docs change)          Querying (every question)

data/raw/*.pdf                                    question
   │  ingest.load_pdf                                │  retrieve.embed_query   (adds bge query prefix)
   ▼                                                 ▼
pages {source, page, text}                        query vector
   │  ingest.chunk_pages                             │  retrieve.retrieve      (cosine top-k in Chroma)
   ▼                                                 ▼
chunks {id, text, source, page}                   top-k chunks + scores
   │  index.embed_documents                          │  generate.build_prompt  (labels: [file p.N])
   ▼                                                 ▼
vectors                                           grounded prompt
   │  index.build_index                              │  generate.generate      (Ollama, local Qwen 2.5)
   ▼                                                 ▼
chroma_db/  ─────────────────────────────────►    answer with citations, or the refusal
```

`generate.ask(question)` runs the whole query half. The CLI (`python -m gbi_rag.generate`), the Streamlit app, and the smoke test all call it (the app calls `retrieve` and `generate` separately so it can show a spinner and the sources).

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

Command: `uv run python -m gbi_rag.index`

### 1. Load PDFs → `ingest.load_pdf`, `ingest.load_all`

pypdf extracts the text of each page. We keep one record per page: `{source, page, text}`, where `source` is the file name and `page` is the 1-based page number in the PDF. Pages with no extractable text (blank pages, pure images) are skipped.

**Why keep page metadata:** citations. Every chunk remembers exactly which file and page it came from, so the answer can say `[ggp-nc-section6.pdf p.19]` and a reader can check it.

**Gotcha:** `page` is the PDF's own page index (what your PDF viewer shows in its page box), not the number printed on the page. In the test PDF, PDF page 21 has "Page 52" printed in its header. Citations always use the PDF index.

### 2. Chunk → `ingest.chunk_text`, `ingest.chunk_pages`

Each page's text is cut into windows of **800 characters**, each starting 650 characters after the previous one, so neighboring chunks share **150 characters** of overlap. Chunk ids look like `ggp-nc-section6.pdf-p19-c0`.

**Why chunk at all:** a whole page or document is too much text to compare to a short question; the match gets diluted. Small chunks let retrieval find the specific passage, and keep the prompt short.

**Why 800 characters:** roughly a paragraph or two (about 150–200 words). Big enough to hold a complete instruction or definition, small enough that 5 of them fit easily in the model's context and stay on-topic. It's a common starting point, not a tuned value.

**Why overlap:** fixed-size cuts land mid-sentence. If an important sentence straddles a boundary, the overlap means at least one chunk contains it whole.

**Why chunks never cross pages:** so each chunk has exactly one page to cite. The cost is that a passage running across a page break gets split.

**Why characters, not tokens or sentences:** simplest thing that works, and easy to test. Smarter splitting is a later knob.

### 3. Embed → `index.embed_documents`

An **embedding** turns text into a list of numbers (a vector, 384 numbers for our model) such that texts with similar meaning get vectors pointing in similar directions. We use `BAAI/bge-small-en-v1.5` through sentence-transformers. Vectors are **normalized** (scaled to length 1), and encoded in batches of 32 for speed.

**Why local embeddings:** the documents are under NDA. Running the embedding model on our own machine means document text is never sent to an API at index time. bge-small is also small (about 130 MB), fast on a laptop CPU, and ranks well for English retrieval.

### 4. Store → `index.build_index`

We store each chunk's id, text, metadata (`source`, `page`), and our vector in a **Chroma** collection persisted to `chroma_db/`. The collection uses **cosine distance**. We pass `embedding_function=None` so Chroma never computes embeddings itself; we always supply them. Chroma's anonymous telemetry is turned off.

**Why we compute embeddings ourselves:** one place controls the model and its settings (normalization, and the query prefix below), and it's visible in our code rather than hidden inside Chroma.

**Why rebuild from scratch:** `build_index` deletes and recreates the collection every time. Incremental updates would need to track which chunks changed, were removed, or were made with different settings. For a handful of PDFs a full rebuild takes seconds and guarantees the index matches the current docs and settings exactly. Note `chroma_db/` stores chunk text, so it's NDA material and gitignored.

## Query half

Command: `uv run python -m gbi_rag.generate "question"` or the Streamlit app.

### 5. Embed the question → `retrieve.embed_query`

The question is embedded with the same model, but first prefixed with `Represent this sentence for searching relevant passages: `.

**Why the query prefix:** bge models were trained with this instruction on the *question* side, so short questions land closer to the passages that answer them. It goes on queries **only**; documents are embedded without it, as the model was trained. Forgetting it, or adding it to documents, quietly degrades retrieval.

### 6. Retrieve → `retrieve.retrieve`

Chroma returns the **top-k** (default 5) chunks closest to the question vector, with their cosine distance. We report `score = 1 - distance`, the **cosine similarity**: 1.0 means pointing the same way, around 0.4–0.5 means unrelated for this model. In testing, relevant chunks scored about 0.75–0.85 and an off-topic question's best match scored about 0.45.

**Why cosine similarity:** it compares the direction of vectors, not their length, which is what embedding models are trained for. With normalized vectors it's also cheap.

**Why top-k = 5:** enough to catch an answer spread over neighboring chunks or pages, few enough to keep the prompt short and focused for a small model. Too many chunks adds noise the model may cite wrongly.

The embedding model and Chroma collection are cached (`functools.lru_cache`, and `st.cache_resource` in the app), so they load once per process instead of on every question.

### 7. Build the grounded prompt → `generate.build_prompt`, `generate.SYSTEM_PROMPT`

Each chunk is placed under its label, e.g. `[ggp-nc-section6.pdf p.19]`, followed by the question and a one-line reminder to cite after every sentence. The system prompt has four rules: use only the sources, cite every claim with its label (one label per bracket), reply with an exact refusal if the answer isn't there, be concise. It ends with a two-line example of the citation style.

**Why so short and explicit:** small models follow a few clear rules better than a long nuanced prompt. In testing, the 7B model ignored "cite every claim" until the prompt included a concrete example and a reminder at the end of the user message (small models weigh the most recent instruction heavily). Before that it lumped all citations into one bracket at the end, e.g. `[file p.19, p.20, p.21]`; `generate.cited_labels` still parses those combined forms in case it happens.

**Why the exact refusal string:** `I couldn't find that in the GBI documents.` A fixed string is easy to detect in code and tests (the smoke test checks for it), and tells the user plainly that the documents don't cover the question, instead of letting the model fall back on its general knowledge. If retrieval returns nothing, `generate` returns the refusal without calling the model.

### 8. Generate → `generate.generate`, `generate.ask`

The prompt goes to Ollama through the `ollama` Python package (a client for the Ollama app on localhost) with `temperature=0.1` (near-deterministic, sticks to the text) and `num_ctx=8192` tokens of context (room for the system prompt, 5 chunks of ~200 tokens, and the answer). `generate` branches on `LLM_PROVIDER`; only `ollama` exists today, so adding a hosted provider later means adding one branch in this one file.

**Why a local quantized model (Qwen 2.5 7B Instruct, Q4_K_M):** see [ADR 0002](adr/0002-local-llm.md). In short: free, private (NDA text never leaves the machine), and good enough, because in RAG the model only has to read about 1,000 words of retrieved text and summarize it with citations. It doesn't need to *know* anything about Green Globes. "Q4" quantization stores the weights in about 4 bits instead of 16, cutting memory from ~15 GB to ~4.7 GB with a small quality loss. The 3B variant is for machines under 16 GB RAM.

## Known issues

- **Occasional wrong page citation.** In the smoke test, the renovation question was answered correctly from p.2 and p.14, but the model cited p.32 (which was also retrieved, but doesn't mention renovations). A likely cause is that each page's text begins with its own printed page number ("...Program Page 33"), which competes with our `p.N` labels. Candidates: strip the repeated header line during ingest, or move to a citation format the model is less likely to confuse.

## Knobs to tune later

| Knob | Where | What it affects |
|---|---|---|
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `.env` / `config.py` | Granularity of retrieval. Requires rebuilding the index |
| Chunking strategy (sentence/paragraph-aware, headers, crossing page breaks) | `ingest.chunk_text` | Cleaner chunks, fewer split sentences |
| Header/footer stripping | `ingest.load_pdf` | Removes repeated boilerplate and printed page numbers |
| `EMBED_MODEL` (e.g. `bge-base-en-v1.5`) | `.env` | Retrieval quality vs speed. Requires rebuilding the index |
| `TOP_K` | `.env` | Recall vs prompt noise |
| Score threshold (drop chunks below e.g. 0.6) | `retrieve.retrieve` | Lets off-topic questions refuse without calling the LLM |
| Re-ranking (cross-encoder over the top 20) | new step after retrieve | Better ordering of the top-k |
| System prompt wording and example | `generate.SYSTEM_PROMPT` | Citation format, refusal reliability |
| `LLM_MODEL` (3B vs 7B, other models) | `.env` | Answer quality vs speed and RAM |
| `LLM_TEMPERATURE`, `LLM_NUM_CTX` | `.env` | Determinism; how much text fits in the prompt |
| Eval set | `eval/questions.jsonl`, `scripts/run_smoke.py` | How we measure all of the above. Today it only checks citation/refusal behavior, not correctness |
