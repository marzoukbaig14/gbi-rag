#!/usr/bin/env bash
# One-time (and safe to re-run) setup for gbi-rag on macOS and Linux.
# Usage: ./scripts/setup.sh   (from anywhere; it switches to the repo root)
set -euo pipefail

cd "$(dirname "$0")/.."

OS="$(uname -s)"
step() { printf '\n==> %s\n' "$1"; }
ok()   { printf '  ✓ %s\n' "$1"; }
fail() { printf '  ✗ %s\n' "$1" >&2; exit 1; }

step "Checking that uv is installed"
if ! command -v uv >/dev/null 2>&1; then
  printf '  uv is not installed. Install it with:\n\n'
  printf '    curl -LsSf https://astral.sh/uv/install.sh | sh\n\n'
  printf '  Then open a new terminal and re-run ./scripts/setup.sh\n'
  exit 1
fi
ok "uv $(uv --version | awk '{print $2}')"

step "Checking that Ollama is installed and running"
if ! command -v ollama >/dev/null 2>&1; then
  if [ "$OS" = "Darwin" ]; then
    printf '  Ollama is not installed. Install it with ONE of:\n\n'
    printf '    download the app from https://ollama.com/download   (recommended)\n'
    printf '    brew install --cask ollama-app                       # same app via Homebrew\n\n'
    printf '  Then open the Ollama app (it runs in the menu bar) and re-run ./scripts/setup.sh\n'
  else
    printf '  Ollama is not installed. Install it with:\n\n'
    printf '    curl -fsSL https://ollama.com/install.sh | sh\n\n'
    printf '  Then re-run ./scripts/setup.sh\n'
  fi
  exit 1
fi
if ! ollama list >/dev/null 2>&1; then
  if [ "$OS" = "Darwin" ]; then
    printf '  Ollama is installed but not running. Start it with ONE of:\n\n'
    printf '    open -a Ollama                    # if you installed the Ollama app\n'
    printf '    brew services start ollama        # if you installed the Homebrew formula\n'
    printf '    ollama serve                      # or run the server in a separate terminal\n\n'
  else
    printf '  Ollama is installed but not running. Start it with ONE of:\n\n'
    printf '    sudo systemctl start ollama       # if installed as a service\n'
    printf '    ollama serve                      # or run the server in a separate terminal\n\n'
  fi
  printf '  Then re-run ./scripts/setup.sh\n'
  exit 1
fi
ok "Ollama is running"

step "Installing Python and packages with uv sync (creates .venv from uv.lock)"
uv sync
ok "Python environment ready in .venv"

step "Creating .env from .env.example (kept if it already exists)"
if [ -f .env ]; then
  ok ".env already exists, left unchanged"
else
  cp .env.example .env
  ok "Created .env"
fi

LLM_MODEL="$(uv run --quiet python -c 'from gbi_rag import config; print(config.LLM_MODEL)' 2>/dev/null)"
EMBED_MODEL="$(uv run --quiet python -c 'from gbi_rag import config; print(config.EMBED_MODEL)' 2>/dev/null)"

step "Pulling the LLM $LLM_MODEL with Ollama (several GB the first time)"
ollama pull "$LLM_MODEL" || fail "ollama pull $LLM_MODEL failed. Check the tag in .env and your internet connection."
ok "Model $LLM_MODEL available"

step "Downloading the embedding model $EMBED_MODEL (cached after the first time)"
uv run --quiet python -c 'from gbi_rag.index import get_embedder; get_embedder()' 2>/dev/null \
  || fail "Could not download $EMBED_MODEL. Check your internet connection."
ok "Embedding model cached"

step "Creating data/raw/ for the source PDFs"
mkdir -p data/raw
ok "data/raw/ exists (gitignored)"

cat <<'NEXT'

Setup complete. Next steps:

  1. Put the GBI PDFs (shared outside git, under NDA) in data/raw/
  2. Build the index:   uv run python -m gbi_rag.index
  3. Run the app:       uv run streamlit run app/streamlit_app.py
     Or ask from CLI:   uv run python -m gbi_rag.generate "How do I register a project?"
  4. Smoke test:        uv run python scripts/run_smoke.py

NEXT
