# One-time (and safe to re-run) setup for gbi-rag on Windows PowerShell.
# Usage, from the repo root:   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = 'Stop'

Set-Location (Join-Path $PSScriptRoot '..')

$Check = [char]0x2713
function Step($msg) { Write-Host "`n==> $msg" }
function Ok($msg)   { Write-Host "  $Check $msg" -ForegroundColor Green }
function Fail($msg) { Write-Host "  x $msg" -ForegroundColor Red; exit 1 }

Step 'Checking that uv is installed'
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host '  uv is not installed. Install it with ONE of:'
    Write-Host ''
    Write-Host '    winget install --id=astral-sh.uv -e'
    Write-Host '    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    Write-Host ''
    Write-Host '  Then open a NEW PowerShell window and re-run this script.'
    exit 1
}
Ok ("uv " + ((uv --version) -split ' ')[1])

Step 'Checking that Ollama is installed and running'
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host '  Ollama is not installed. Install it with ONE of:'
    Write-Host ''
    Write-Host '    winget install --id=Ollama.Ollama -e'
    Write-Host '    or download it from https://ollama.com/download'
    Write-Host ''
    Write-Host '  Then start Ollama from the Start menu, open a NEW PowerShell window, and re-run this script.'
    exit 1
}
& ollama list *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host '  Ollama is installed but not running. Start it with ONE of:'
    Write-Host ''
    Write-Host '    Start menu -> Ollama              (runs in the system tray)'
    Write-Host '    ollama serve                      (or run the server in a separate window)'
    Write-Host ''
    Write-Host '  Then re-run this script.'
    exit 1
}
Ok 'Ollama is running'

Step 'Installing Python and packages with uv sync (creates .venv from uv.lock)'
& uv sync
if ($LASTEXITCODE -ne 0) { Fail 'uv sync failed.' }
Ok 'Python environment ready in .venv'

Step 'Creating .env from .env.example (kept if it already exists)'
if (Test-Path .env) {
    Ok '.env already exists, left unchanged'
} else {
    Copy-Item .env.example .env
    Ok 'Created .env'
}

$LlmModel   = (& uv run --quiet python -c 'from gbi_rag import config; print(config.LLM_MODEL)' 2>$null | Select-Object -Last 1).Trim()
$EmbedModel = (& uv run --quiet python -c 'from gbi_rag import config; print(config.EMBED_MODEL)' 2>$null | Select-Object -Last 1).Trim()

Step "Pulling the LLM $LlmModel with Ollama (several GB the first time)"
& ollama pull $LlmModel
if ($LASTEXITCODE -ne 0) { Fail "ollama pull $LlmModel failed. Check the tag in .env and your internet connection." }
Ok "Model $LlmModel available"

Step "Downloading the embedding model $EmbedModel (cached after the first time)"
& uv run --quiet python -c 'from gbi_rag.index import get_embedder; get_embedder()' 2>$null
if ($LASTEXITCODE -ne 0) { Fail "Could not download $EmbedModel. Check your internet connection." }
Ok 'Embedding model cached'

Step 'Creating data\incoming\, data\reference\ and data\eval\'
New-Item -ItemType Directory -Force -Path data\incoming, data\reference, data\eval | Out-Null
Ok 'data folders exist (gitignored)'

Write-Host @'

Setup complete. Next steps:

  1. Copy the GBI zips from the team's shared copy (NDA, never committed) into data\incoming\
     and, if it has them, its reference\, eval\ and corrections.csv into data\
  2. Run discovery:     uv run python -m gbi_rag.discovery
  3. Build the index:   uv run python -m gbi_rag.index
  4. Run the app:       uv run streamlit run app/streamlit_app.py
  5. Run the eval:      uv run python -m gbi_rag.eval --config v1.1

'@
