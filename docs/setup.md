# Setup guide

This guide takes you from a fresh machine to asking questions about the GBI documents. It assumes you know basic Python and git, and have never used uv, Ollama, or RAG before.

- [Requirements](#requirements)
- [How the pieces fit](#how-the-pieces-fit)
- [Step-by-step setup](#step-by-step-setup): [Mac](#mac) · [Windows](#windows) · [Linux](#linux)
- [Daily use](#daily-use)
- [Document discovery](#document-discovery)
- [Updating](#updating)
- [Changing settings](#changing-settings)
- [Troubleshooting](#troubleshooting)
- [Team workflow](#team-workflow)

---

## Requirements

| | |
|---|---|
| **OS** | macOS (Apple Silicon or Intel), Windows 10/11, or Linux (x86-64 or ARM64) |
| **RAM** | 16 GB or more for the default 7B model. 8 GB minimum with the 3B model (see [Changing settings](#changing-settings)) |
| **Disk** | About 7 GB free with the 7B model: LLM 4.7 GB, embedding model 0.13 GB, Python packages (.venv) 1.4 GB, plus room for the index. About 4 GB with the 3B model (1.9 GB) |
| **Tools** | git, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com). `gh` (GitHub CLI) is optional but makes cloning and PRs easier |
| **Network** | Needed once to download packages and models. After that everything runs offline |

You do **not** need to install Python yourself: uv downloads Python 3.12 for this project.

---

## How the pieces fit

There are three moving parts:

1. **Ollama** is a system-wide app (like Docker or Postgres). It runs in the background and serves the LLM over HTTP at `http://localhost:11434`. You install it once; it is not a Python package. The model weights (`qwen2.5:7b-instruct-q4_K_M`) are downloaded into Ollama's own storage with `ollama pull`.
2. **The `ollama` Python package** inside our virtual environment is just a *client*. When our code calls `ollama.chat(...)`, it sends an HTTP request to the Ollama app on localhost. If the app isn't running, the client can't connect. Nothing is sent over the internet.
3. **uv** manages Python for this repo. `uv sync` creates `.venv/` (the virtual environment) and installs the exact package versions pinned in `uv.lock`, so every teammate gets identical versions. `uv run <command>` runs a command inside `.venv` without you having to activate it. You can still `source .venv/bin/activate` if you prefer.

The embedding model (`BAAI/bge-small-en-v1.5`) is different from the LLM: it is a small model run directly by Python (sentence-transformers), downloaded once from Hugging Face into a shared cache.

### Where everything lives

```
System-wide (outside the repo)
├── Ollama app                     /Applications/Ollama.app, or `ollama` on your PATH
├── LLM weights                    ~/.ollama/models/                       (Windows: %USERPROFILE%\.ollama\models)
└── Embedding model                ~/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/

gbi-rag/ (the repo)
├── .venv/                         Python + packages, made by `uv sync`      [gitignored]
├── uv.lock                        exact package versions                    [committed]
├── .env                           your local settings                       [gitignored]
├── .env.example                   template for .env                         [committed]
├── data/raw/                      NDA source PDFs                           [gitignored]
├── data/incoming/                 zipped doc batches for discovery          [gitignored]
├── data/reference/                GBI briefs about the docs (not indexed)   [gitignored]
├── data/extracted/, data/sorted/  discovery outputs (see Document discovery) [gitignored]
├── data/catalog.csv               one row per discovered file               [gitignored]
└── chroma_db/                     vector index (contains chunk text)        [gitignored]
```

---

## Step-by-step setup

Pick your OS. After every step there is a **Verify** command and what you should see.

### Mac

**1. Install git.** Most Macs already have it. If not, this installs Apple's command line tools (which include git):

```bash
xcode-select --install
```

Verify:

```bash
git --version
```

You should see `git version 2.x.x`.

**2. Install uv.**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen your terminal so `uv` is on your PATH. (With Homebrew, `brew install uv` also works.)

Verify:

```bash
uv --version
```

You should see `uv 0.x.x`.

**3. Install and start Ollama.** Download the Mac app from https://ollama.com/download, drag it to Applications, and open it. A llama icon appears in the menu bar; it keeps running in the background. (Homebrew alternative: `brew install --cask ollama-app`.)

Verify:

```bash
ollama list
```

You should see a header line `NAME  ID  SIZE  MODIFIED` (empty list is fine). If you see `could not connect to ollama server`, the app isn't running: open it from Applications.

**4. Clone the repo.** The repo is private, so you need to be a collaborator and be signed in. With gh:

```bash
gh auth login
```

```bash
gh repo clone marzoukbaig14/gbi-rag ~/code/gbi-rag
```

```bash
cd ~/code/gbi-rag
```

(Without gh: `git clone https://github.com/marzoukbaig14/gbi-rag.git` and sign in when prompted.)

Verify:

```bash
git status
```

You should see `On branch main` and `nothing to commit, working tree clean`.

**5. Run the setup script.** It checks uv and Ollama, runs `uv sync`, creates `.env`, pulls the LLM (4.7 GB, takes a few minutes the first time), downloads the embedding model, and creates `data/raw/`. It is safe to run again.

```bash
./scripts/setup.sh
```

Verify: the last lines read `Setup complete. Next steps:`, every step above shows a `✓`, and:

```bash
ollama list
```

lists `qwen2.5:7b-instruct-q4_K_M` (about 4.7 GB).

**6. Add the PDFs.** The GBI source documents are under NDA. They are shared with you outside git (for example via a shared drive) and must **never** be committed, pasted into issues or PRs, or uploaded anywhere. Copy them into `data/raw/`:

```bash
cp ~/Downloads/*.pdf data/raw/
```

`data/` is gitignored, so git won't pick them up. Verify:

```bash
ls data/raw
```

You should see your `.pdf` files. And:

```bash
git status --short
```

should print nothing for `data/`.

**7. Build the index.** This reads every PDF, splits it into chunks, embeds them, and writes `chroma_db/`. It takes under a minute for a few PDFs.

```bash
uv run python -m gbi_rag.index
```

Verify: the last line reads like `Indexed 101 chunks from 42 pages into 'gbi_docs' at .../chroma_db` (your numbers depend on your PDFs). Warnings about `Redirects are currently not supported` or `unauthenticated requests to the HF Hub` are harmless.

**8. Run the app.**

```bash
uv run streamlit run app/streamlit_app.py
```

The terminal prints `You can now view your Streamlit app in your browser` and a URL. Open http://localhost:8501 in your browser (it doesn't open by itself; `.streamlit/config.toml` turns that off so Streamlit's first-run email prompt doesn't block startup). Verify: type `How do I register a project?` and you get an answer with citations like `[ggp-nc-section6.pdf p.19]` and a **Sources** expander. The first time, the page itself takes about 15 s to appear (it loads the embedding model) and the first answer takes 10–30 s while Ollama loads the LLM into memory. The app only listens on localhost, so others on your network can't open it. Stop the app with Ctrl+C.

### Windows

Use **PowerShell** for all commands.

**1. Install git.**

```powershell
winget install --id Git.Git -e
```

Close and reopen PowerShell. Verify: `git --version` prints `git version 2.x.x.windows.x`.

**2. Install uv.**

```powershell
winget install --id=astral-sh.uv -e
```

(Alternative: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.) Close and reopen PowerShell. Verify: `uv --version` prints `uv 0.x.x`.

**3. Install and start Ollama.**

```powershell
winget install --id=Ollama.Ollama -e
```

(Or download the installer from https://ollama.com/download.) Start **Ollama** from the Start menu; it runs in the system tray. Verify: `ollama list` prints the `NAME  ID  SIZE  MODIFIED` header.

**4. Clone the repo.**

```powershell
winget install --id GitHub.cli -e
```

```powershell
gh auth login
```

```powershell
gh repo clone marzoukbaig14/gbi-rag $HOME\code\gbi-rag
```

```powershell
cd $HOME\code\gbi-rag
```

Verify: `git status` shows `On branch main`.

**5. Run the setup script.** Windows blocks scripts by default, so run it with a one-time bypass (this doesn't change any system setting):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Verify: every step shows a `✓`, it ends with `Setup complete. Next steps:`, and `ollama list` shows `qwen2.5:7b-instruct-q4_K_M`.

**6. Add the PDFs** (NDA: never commit them, see the Mac step 6 note) into `data\raw\`:

```powershell
Copy-Item $HOME\Downloads\*.pdf data\raw\
```

Verify: `dir data\raw` lists them and `git status --short` shows nothing under `data/`.

**7. Build the index.**

```powershell
uv run python -m gbi_rag.index
```

Verify: the last line reads `Indexed N chunks from M pages into 'gbi_docs' ...`.

**8. Run the app.**

```powershell
uv run streamlit run app/streamlit_app.py
```

Verify as in Mac step 8.

### Linux

Commands are for Ubuntu/Debian; use your distro's package manager otherwise.

**1. Install git.**

```bash
sudo apt update && sudo apt install -y git curl
```

Verify: `git --version` prints `git version 2.x.x`.

**2. Install uv.**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal. Verify: `uv --version` prints `uv 0.x.x`.

**3. Install and start Ollama.**

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

The installer sets Ollama up as a systemd service that starts automatically. If it isn't running, start it with `sudo systemctl start ollama`, or run `ollama serve` in a separate terminal. Verify: `ollama list` prints the `NAME  ID  SIZE  MODIFIED` header.

**4. Clone the repo.** Install gh (see https://github.com/cli/cli/blob/trunk/docs/install_linux.md), then:

```bash
gh auth login
```

```bash
gh repo clone marzoukbaig14/gbi-rag ~/code/gbi-rag && cd ~/code/gbi-rag
```

Verify: `git status` shows `On branch main`.

**5. Run the setup script.**

```bash
./scripts/setup.sh
```

Verify as in Mac step 5.

**6. Add the PDFs** (NDA: never commit them) into `data/raw/`, then verify with `ls data/raw` and `git status --short`.

**7. Build the index.**

```bash
uv run python -m gbi_rag.index
```

**8. Run the app.**

```bash
uv run streamlit run app/streamlit_app.py
```

Verify as in Mac steps 7 and 8.

---

## Daily use

**Start Ollama** if it isn't running (Mac: open the Ollama app; Windows: Start menu → Ollama; Linux: `sudo systemctl start ollama`). Check with `ollama list`.

**Run the app:**

```bash
uv run streamlit run app/streamlit_app.py
```

then open http://localhost:8501. Stop it with Ctrl+C.

**Ask one question from the command line.** Prints the answer, then the retrieved sources with `*` next to the ones the answer cited:

```bash
uv run python -m gbi_rag.generate "How do I register a project?"
```

**Preview loading and chunking** without touching the index:

```bash
uv run python -m gbi_rag.ingest
```

**Run the tests** (fast; they don't need Ollama or the PDFs):

```bash
uv run pytest
```

**Run the smoke test.** It asks every question in `eval/questions.jsonl` (5 the test PDF can answer, 1 it can't) and prints each answer and the pages it cited. It needs Ollama running and the index built from `ggp-nc-section6.pdf`:

```bash
uv run python scripts/run_smoke.py
```

Expect each answerable question to get an answer with citations, and the last one to get exactly `I couldn't find that in the GBI documents.`

---

## Document discovery

Use this when GBI sends a new batch of zipped documents, before indexing them. It tells you what's in the batch, what's duplicated, and what's useful. Design: [ADR 0003](adr/0003-discovery-pipeline.md); how it works: [how-it-works.md](how-it-works.md#before-indexing-document-discovery).

**1. Check the repo is not in OneDrive.** On Macs where `~/Desktop` and `~/Documents` sync to OneDrive, the repo must live elsewhere (for example `~/code`):

```bash
realpath .
```

The output must not contain `OneDrive` or `CloudStorage`. The pipeline checks this itself and refuses to run if it does.

**2. Put the zips in `data/incoming/`.** Copy only the GBI zips. Briefs *about* the documents (data guides, test question lists) go in `data/reference/` instead. They are not corpus documents.

```bash
mkdir -p data/incoming data/reference
```

```bash
git check-ignore -v data/incoming
```

should print the `data/` rule from `.gitignore`.

**3. Make sure Ollama is running** with the model from `LLM_MODEL` (`ollama list`). Tagging calls it at `http://localhost:11434` only.

**4. Run discovery.**

```bash
uv run python -m gbi_rag.discovery
```

The first run tags every distinct document with Qwen, at about 5–10 s each. Later runs reuse the cache in `data/cache/tags.json` and only tag new or changed files. To rebuild the outputs without any LLM calls:

```bash
uv run python -m gbi_rag.discovery --skip-tagging
```

Verify: it ends with `Done. N files, M after removing duplicates.` and lists these outputs:

| Output | What it is |
|---|---|
| `data/extracted/` | Unzipped originals, nested zips included. Never edited |
| `data/catalog.csv` | One row per file: type, size, pages, sha256, title, date, version, GBI header fields, extraction quality, duplicate group, Qwen tags, corrections, final tags, sorted path |
| `data/sorted/<program>/<doc_type>/` | Renamed copies (`nc-2021-6.2.1-volatile-organic-compounds.md`). Duplicates and older versions are in `_archive/`. Rebuilt on every run |
| `data/sorted/README.md` | What's in each folder |
| `data/reports/discovery-stats.md` | Counts, overlap between zips, duplicate groups, extraction and tagging problems |
| `data/logs/discovery.log` | Full log, including unsupported file types |

**5. Fix wrong tags.** Don't edit the catalog by hand: the next run overwrites it. Add a row to `data/corrections.csv` instead, with the header `sha256,field,value,reason`. `field` is one of `program`, `doc_type`, `assessment_areas` (separate several with `;`), `relevance` or `summary`, and `value` must be one of the allowed values in `src/gbi_rag/discovery/tag.py`. Then rerun with `--skip-tagging`. The fix shows in the catalog's `corrected` column and the file moves to its new folder.

---

## Updating

After `git pull`:

1. Install any new or changed packages:

   ```bash
   uv sync
   ```

2. If `LLM_MODEL` changed in `src/gbi_rag/config.py` or your `.env`, pull the new model (re-running `./scripts/setup.sh` does this too):

   ```bash
   ollama pull <new-tag>
   ```

3. If the PDFs in `data/raw/` changed, or `EMBED_MODEL`, `CHUNK_SIZE`, or `CHUNK_OVERLAP` changed, rebuild the index and restart the app:

   ```bash
   uv run python -m gbi_rag.index
   ```

---

## Changing settings

Settings are defined with defaults in `src/gbi_rag/config.py`. Override any of them in `.env` (created from `.env.example`, which explains every setting). Edit `.env` in any text editor, then restart the app or CLI.

Common cases:

- **Switch to the 3B model** (machines under 16 GB RAM, or if answers are too slow):

  ```
  LLM_MODEL=qwen2.5:3b-instruct-q4_K_M
  ```

  then pull it with `ollama pull qwen2.5:3b-instruct-q4_K_M`. No index rebuild needed.

- **Retrieve more or fewer chunks per question:** `TOP_K=8`. No rebuild needed.

- **Change chunk size:** `CHUNK_SIZE=1000` and `CHUNK_OVERLAP=200` (overlap must be smaller than size). **Rebuild the index.**

| Setting changed | Rebuild index? | Other action |
|---|---|---|
| `LLM_MODEL` | No | `ollama pull <tag>` |
| `LLM_TEMPERATURE`, `LLM_NUM_CTX`, `TOP_K` | No | Restart app |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | **Yes** | |
| `EMBED_MODEL` | **Yes** | First run downloads the new model |
| `RAW_DIR`, `CHROMA_DIR`, `COLLECTION` | **Yes** (or point at an existing index) | |

---

## Troubleshooting

**Ollama not running / connection refused on port 11434**
- Symptom: `Error: Can't reach Ollama at http://localhost:11434`, `could not connect to ollama server`, or the app says "Ollama isn't running".
- Cause: the Ollama app/server isn't started (it doesn't always start after a reboot).
- Fix: Mac: open the Ollama app (or `brew services start ollama` if you installed the Homebrew formula). Windows: Start menu → Ollama. Linux: `sudo systemctl start ollama`. Any OS: `ollama serve` in a separate terminal. Check with `ollama list`.

**Model not found**
- Symptom: `Ollama model 'qwen2.5:7b-instruct-q4_K_M' is not installed`, or a 404 from Ollama.
- Cause: the model in `LLM_MODEL` was never pulled (or `.env` names a different tag).
- Fix: `ollama pull <the tag from the message>`. Check what you have with `ollama list`.

**Out of memory or very slow answers**
- Symptom: answers take more than a minute, the machine swaps heavily, or Ollama reports a memory error.
- Cause: the 7B model needs about 6 GB of free RAM while running; machines with 8–16 GB or many open apps struggle.
- Fix: switch to the 3B model (see [Changing settings](#changing-settings)). Closing other heavy apps also helps. Note the *first* answer after starting Ollama is always slower because the model is loading.

**Index empty or collection not found**
- Symptom: `Index 'gbi_docs' not found` / `is empty`, or the app says the index hasn't been built.
- Cause: you haven't built the index yet, `data/raw/` was empty when you built it, or `CHROMA_DIR`/`COLLECTION` in `.env` point somewhere else.
- Fix: add PDFs to `data/raw/`, then `uv run python -m gbi_rag.index`, then reload the app.

**No PDFs found in data/raw**
- Symptom: `No PDFs found in .../data/raw` or `No PDF text found`.
- Cause: the folder is empty, the files aren't `.pdf`, or the PDFs are scanned images with no text layer.
- Fix: copy the PDFs into `data/raw/` (the repo root's `data/raw/`, not a subfolder). Scanned PDFs need OCR first; ask the team.

**`uv: command not found`**
- Cause: uv isn't installed, or your terminal was opened before installing it.
- Fix: install uv (see your OS's step 2), then open a **new** terminal. On Mac/Linux, `source ~/.local/bin/env` also works in the current terminal.

**Slow first run**
- Symptom: the first `setup.sh`, index build, or question takes minutes.
- Cause: the LLM (4.7 GB) and embedding model are downloading, and the LLM is loading into memory.
- Fix: wait. These are one-time downloads; later runs reuse the cache.

**Changed the embedding model without rebuilding the index**
- Symptom: Chroma errors about embedding dimension, or retrieval returns irrelevant chunks.
- Cause: the index was built with one embedding model and questions are embedded with another. Their vectors aren't comparable.
- Fix: always rebuild after changing `EMBED_MODEL`: `uv run python -m gbi_rag.index`.

**The app doesn't start, or the terminal asks for an email**
- Symptom: `uv run streamlit run ...` shows `Welcome to Streamlit!` and waits at `Email:`, or nothing loads at http://localhost:8501.
- Cause: Streamlit's first-run prompt. The repo's `.streamlit/config.toml` (`headless = true`) disables it, so you only see this if that file is missing or you run Streamlit from a different folder.
- Fix: run the command from the repo root, or just press Enter at the prompt. If port 8501 is busy, add `--server.port 8502`.

**Windows PowerShell blocks the setup script**
- Symptom: `setup.ps1 cannot be loaded because running scripts is disabled on this system`.
- Cause: Windows' default execution policy blocks unsigned scripts.
- Fix: run it with a one-time bypass: `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1`. Or allow local scripts for your user only: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

## Team workflow

- **One branch per feature.** Start from an up-to-date main:

  ```bash
  git switch main && git pull && git switch -c feat/short-description
  ```

- **Open a PR with gh** when the feature is ready:

  ```bash
  git push -u origin HEAD
  ```

  ```bash
  gh pr create --fill
  ```

- **Never commit `data/`, `chroma_db/`, or `.env`.** They are gitignored, but check before every commit:

  ```bash
  git status
  ```

  Nothing under `data/`, `chroma_db/`, or `.env` should appear. To double-check a specific file is ignored: `git check-ignore -v data/raw/<file>.pdf` should print the `.gitignore` rule that ignores it.
- **Never paste source document text** into commits, issues, or PRs. Refer to documents by file name and page number instead.
- Decisions are recorded in [docs/adr/](adr/). To change one, propose a new ADR in a PR.
