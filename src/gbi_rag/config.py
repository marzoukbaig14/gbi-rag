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


# Paths
RAW_DIR: Path = _path("RAW_DIR", "data/raw")
CHROMA_DIR: Path = _path("CHROMA_DIR", "chroma_db")
COLLECTION: str = _str("COLLECTION", "gbi_docs")

# Embedding and chunking
EMBED_MODEL: str = _str("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_SIZE: int = _int("CHUNK_SIZE", 800)
CHUNK_OVERLAP: int = _int("CHUNK_OVERLAP", 150)

# Retrieval
TOP_K: int = _int("TOP_K", 5)

# LLM
LLM_PROVIDER: str = _str("LLM_PROVIDER", "ollama")
LLM_MODEL: str = _str("LLM_MODEL", "qwen2.5:7b-instruct-q4_K_M")
LLM_TEMPERATURE: float = _float("LLM_TEMPERATURE", 0.1)
LLM_NUM_CTX: int = _int("LLM_NUM_CTX", 8192)
