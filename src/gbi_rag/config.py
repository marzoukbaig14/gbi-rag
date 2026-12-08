"""Project settings, loaded from .env with defaults.

Every setting can be overridden by an environment variable of the same name
(usually set in .env). Relative paths are resolved against the repo root so
commands work from any working directory.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _path(name: str, default: str) -> Path:
    p = Path(os.getenv(name) or default)
    return p if p.is_absolute() else ROOT / p


def _str(name: str, default: str) -> str:
    return os.getenv(name) or default


def _int(name: str, default: int) -> int:
    return int(os.getenv(name) or default)


def _float(name: str, default: float) -> float:
    return float(os.getenv(name) or default)


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if not value else value.strip().lower() in ("1", "true", "yes", "on")


# Paths
RAW_DIR: Path = _path("RAW_DIR", "data/raw")
CATALOG_PATH: Path = _path("CATALOG_PATH", "data/catalog.csv")
SORTED_DIR: Path = _path("SORTED_DIR", "data/sorted")
EVAL_DIR: Path = _path("EVAL_DIR", "data/eval")
# Workspace projects (JSON, gitignored, never indexed; ADR 0006)
PROJECTS_DIR: Path = _path("PROJECTS_DIR", "data/projects")
# Evidence pre-check: largest upload accepted, in MB (text is extracted in memory only)
EVIDENCE_MAX_MB: float = float(os.getenv("EVIDENCE_MAX_MB", "10"))
CHROMA_DIR: Path = _path("CHROMA_DIR", "chroma_db")

# Pipeline: "v1" (structure-aware, ADR 0004) or "naive" (fixed windows, the baseline).
# Each has its own Chroma collection, gbi_v1 or gbi_naive.
PIPELINE: str = _str("PIPELINE", "v1")
PIPELINES = ("naive", "v1")


def collection_name(pipeline: str = PIPELINE) -> str:
    return f"gbi_{pipeline}"

# Embedding and chunking
EMBED_MODEL: str = _str("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_SIZE: int = _int("CHUNK_SIZE", 800)
CHUNK_OVERLAP: int = _int("CHUNK_OVERLAP", 150)

# Retrieval
TOP_K: int = _int("TOP_K", 5)
# v1 only: how many nearest chunks are re-scored with boosts before taking TOP_K.
CANDIDATES: int = _int("CANDIDATES", 40)
# v1: merge BM25 keyword ranks with embedding ranks (reciprocal rank fusion, ADR 0005). Off by default:
# it scored lower on the test set than embeddings + boosts alone (see ADR 0005).
HYBRID: bool = _bool("HYBRID", False)
RRF_K: int = _int("RRF_K", 60)
# v1: at most this many of the TOP_K chunks from one document.
MAX_PER_DOC: int = _int("MAX_PER_DOC", 3)
# v1: a question about the project is refused in code unless a Wake Tech evidence chunk in the
# top k has at least this cosine similarity. Calibrated on dev questions only (ADR 0005).
EVIDENCE_MIN_COSINE: float = _float("EVIDENCE_MIN_COSINE", 0.6)

# LLM
LLM_PROVIDER: str = _str("LLM_PROVIDER", "ollama")
LLM_MODEL: str = _str("LLM_MODEL", "qwen2.5:7b-instruct-q4_K_M")
# 0 = deterministic: the same question gives the same answer in the app and the eval.
LLM_TEMPERATURE: float = _float("LLM_TEMPERATURE", 0.0)
# v1: ask Ollama for JSON matching a schema (answerable, answer, citations, caveats); else plain text.
STRUCTURED: bool = _bool("STRUCTURED", True)
# Passed on every call: Ollama's default (4096) silently truncates longer prompts.
LLM_NUM_CTX: int = _int("LLM_NUM_CTX", 8192)
# Tokens kept free for the answer when fitting retrieved chunks into LLM_NUM_CTX.
ANSWER_RESERVE: int = _int("ANSWER_RESERVE", 1024)
