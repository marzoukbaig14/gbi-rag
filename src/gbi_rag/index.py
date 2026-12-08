"""Embed chunks with a local sentence-transformers model and store them in Chroma."""

from functools import lru_cache

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from gbi_rag import config


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load the embedding model once per process (downloads on first use)."""
    return SentenceTransformer(config.EMBED_MODEL)


def get_client() -> chromadb.ClientAPI:
    """Open the persistent Chroma store at CHROMA_DIR, with telemetry off."""
    return chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def embed_documents(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Embed document chunks. No query prefix: bge uses it for queries only."""
    vectors = get_embedder().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > batch_size,
    )
    return vectors.tolist()


def chunk_metadata(chunk: dict) -> dict:
    """Everything but id and text, as Chroma-safe scalars (str/int/float/bool; None -> "")."""
    return {
        k: (v if isinstance(v, (str, int, float, bool)) else "" if v is None else str(v))
        for k, v in chunk.items()
        if k not in ("id", "text")
    }


def build_index(chunks: list[dict], collection_name: str = config.collection_name()) -> int:
    """Rebuild one Chroma collection from scratch with the given chunks.

    Deletes the collection if it exists, recreates it with cosine distance, embeds
    every chunk ourselves (Chroma's built-in embedding function is disabled), and stores
    ids, documents, every metadata field of the chunk, and embeddings.

    Args:
        chunks: Dicts with id and text plus any metadata (ingest.chunk_v1 / chunk_naive).
        collection_name: Target collection, e.g. config.collection_name("v1").

    Returns:
        Number of chunks indexed.
    """
    client = get_client()
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)
    collection = client.create_collection(
        name=collection_name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    if not chunks:
        return 0

    embeddings = embed_documents([c["text"] for c in chunks])
    batch = client.get_max_batch_size()
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        collection.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[chunk_metadata(c) for c in part],
            embeddings=embeddings[i : i + batch],
        )
    return collection.count()


def main(argv: list[str]) -> int:
    import argparse

    from gbi_rag.ingest import build_chunks, load_corpus

    parser = argparse.ArgumentParser(prog="python -m gbi_rag.index", description="Rebuild the Chroma index.")
    parser.add_argument("--config", choices=[*config.PIPELINES, "all"], default="all",
                        help="which pipeline's collection to rebuild (default: all)")
    args = parser.parse_args(argv)
    try:
        docs = load_corpus()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1
    if not docs:
        print(f"Error: no corpus docs found via {config.CATALOG_PATH}. Run discovery first.")
        return 1
    for pipeline in config.PIPELINES if args.config == "all" else [args.config]:
        chunks = build_chunks(pipeline, docs)
        n = build_index(chunks, config.collection_name(pipeline))
        print(f"Indexed {n} chunks from {len(docs)} docs into '{config.collection_name(pipeline)}' at {config.CHROMA_DIR}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
