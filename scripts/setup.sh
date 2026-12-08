#!/usr/bin/env bash
# Setup for gbi-rag on macOS and Linux. Safe to re-run: finished steps are skipped.
#
#   ./scripts/setup.sh            check prerequisites, install, then (once the zips are in
#                                 data/incoming/) run discovery and build the index
#   ./scripts/setup.sh --rebuild  run discovery and rebuild the index even if they look current
#
# The GBI documents are under NDA and are never committed. Get the zips from the team's
# shared copy and put them in data/incoming/ (see README, Quickstart).
set -euo pipefail

cd "$(dirname "$0")/.."

REBUILD=0
[ "${1:-}" = "--rebuild" ] && REBUILD=1

OS="$(uname -s)"
step() { printf '\n==> %s\n' "$1"; }
ok()   { printf '  ✓ %s\n' "$1"; }
fail() { printf '  ✗ %s\n' "$1" >&2; exit 1; }

# --- 1. prerequisites: check them all, then report everything that's missing at once ---

step "Checking prerequisites"
missing=()
if command -v git >/dev/null 2>&1; then ok "git $(git --version | awk '{print $3}')"
else missing+=("git: run  xcode-select --install  (macOS) or install git with your package manager"); fi

if command -v uv >/dev/null 2>&1; then ok "uv $(uv --version | awk '{print $2}')"
else missing+=("uv: run  curl -LsSf https://astral.sh/uv/install.sh | sh  then open a new terminal"); fi

if ! command -v ollama >/dev/null 2>&1; then
  if [ "$OS" = "Darwin" ]; then
    missing+=("Ollama: download the app from https://ollama.com/download (or  brew install --cask ollama-app ), then open it")
  else
    missing+=("Ollama: run  curl -fsSL https://ollama.com/install.sh | sh")
  fi
elif ! ollama list >/dev/null 2>&1; then
  if [ "$OS" = "Darwin" ]; then
    missing+=("Ollama is installed but not running: run  open -a Ollama  (or  ollama serve  in another terminal)")
  else
    missing+=("Ollama is installed but not running: run  sudo systemctl start ollama  (or  ollama serve  in another terminal)")
  fi
else
  ok "Ollama is running"
fi

case "$PWD" in
  "$HOME/Desktop"*|"$HOME/Documents"*|*OneDrive*|*"Library/CloudStorage"*)
    missing+=("The repo is in a synced folder ($PWD). The NDA docs would sync to the cloud: clone it somewhere else, e.g. ~/code") ;;
esac

if [ ${#missing[@]} -gt 0 ]; then
  printf '\n  Missing (fix these, then re-run ./scripts/setup.sh):\n'
  for m in "${missing[@]}"; do printf '  ✗ %s\n' "$m"; done
  exit 1
fi

# --- 2. install ---

step "Installing Python and packages (uv sync, from uv.lock)"
uv sync --quiet
ok "Python environment ready in .venv"

step "Creating .env from .env.example (kept if it already exists)"
if [ -f .env ]; then ok ".env already exists, left unchanged"
else cp .env.example .env; ok "Created .env"; fi

LLM_MODEL="$(uv run --quiet python -c 'from gbi_rag import config; print(config.LLM_MODEL)' 2>/dev/null)"
EMBED_MODEL="$(uv run --quiet python -c 'from gbi_rag import config; print(config.EMBED_MODEL)' 2>/dev/null)"

step "Pulling the LLM $LLM_MODEL with Ollama (4.7 GB the first time)"
if ollama list | awk 'NR>1 {print $1}' | grep -qx "$LLM_MODEL"; then ok "$LLM_MODEL already pulled"
else ollama pull "$LLM_MODEL" || fail "ollama pull $LLM_MODEL failed. Check the tag in .env and your internet connection."
  ok "Model $LLM_MODEL available"; fi

step "Downloading the embedding model $EMBED_MODEL (cached after the first time)"
uv run --quiet python -c 'from gbi_rag.index import get_embedder; get_embedder()' >/dev/null 2>&1 \
  || fail "Could not download $EMBED_MODEL. Check your internet connection."
ok "Embedding model cached"

mkdir -p data/incoming data/reference data/eval

# --- 3. documents: discovery and index, once the zips are in place ---

step "Looking for the GBI zips in data/incoming/"
shopt -s nullglob
zips=(data/incoming/*.zip)
shopt -u nullglob
if [ ${#zips[@]} -eq 0 ]; then
  cat <<'NOZIPS'
  No zips yet. The GBI documents are under NDA and are not in git.
  Copy the zips from the team's shared copy into data/incoming/ (and, if the shared copy has them,
  its reference/, eval/ and corrections.csv into data/), then re-run ./scripts/setup.sh
NOZIPS
  exit 0
fi
ok "${#zips[@]} zip(s) found"

newer_than() {  # newer_than FILE PATHS...: true if FILE exists and is newer than every path
  [ -e "$1" ] || return 1
  local f="$1"; shift
  for p in "$@"; do [ "$p" -nt "$f" ] && return 1; done
  return 0
}

step "Running document discovery (unzip, catalog, tag with local Qwen, sort)"
extra=()
[ -f data/corrections.csv ] && extra+=(data/corrections.csv)
if [ $REBUILD -eq 0 ] && newer_than data/catalog.csv "${zips[@]}" ${extra[@]+"${extra[@]}"}; then
  ok "data/catalog.csv is newer than the zips, skipped (use --rebuild to force)"
else
  printf '  The first run tags every document with the local model and takes several minutes.\n'
  uv run python -m gbi_rag.discovery || fail "Discovery failed (see the messages above, and docs/setup.md#document-discovery)."
  ok "Catalog in data/catalog.csv, sorted docs in data/sorted/"
fi

step "Building the search index (both collections: gbi_v1 and gbi_naive)"
if [ $REBUILD -eq 0 ] && newer_than chroma_db data/catalog.csv; then
  ok "chroma_db/ is newer than the catalog, skipped (use --rebuild to force)"
else
  uv run python -m gbi_rag.index || fail "Index build failed (see the messages above)."
  touch chroma_db
  ok "Index built in chroma_db/"
fi

step "Running the unit tests"
uv run pytest -q >/dev/null 2>&1 && ok "Tests pass" || fail "Some tests fail: run  uv run pytest  to see which."

if [ -f data/eval/gbi_questions.jsonl ]; then
  EVAL_LINE="  Run the eval:      uv run python -m gbi_rag.eval --config v1.1   (1 to 2 minutes)"
else
  EVAL_LINE="  Run the eval:      first copy gbi_questions.jsonl from the team's shared copy into data/eval/"
fi
cat <<NEXT

Setup complete.

  Run the app:       uv run streamlit run app/streamlit_app.py   then open http://localhost:8501
  Ask from the CLI:  uv run python -m gbi_rag.generate "What does question 6.1.4.1 ask?"
$EVAL_LINE

NEXT
