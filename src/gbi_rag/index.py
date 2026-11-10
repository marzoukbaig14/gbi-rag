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


def build_index(chunks: list[dict]) -> int:
    """Rebuild the Chroma collection from scratch with the given chunks.

    Deletes COLLECTION if it exists, recreates it with cosine distance, embeds
    every chunk ourselves (Chroma's built-in embedding function is disabled),
    and stores ids, documents, metadatas (source, page), and embeddings.

    Args:
        chunks: Output of ingest.chunk_pages (dicts with id, text, source, page).

    Returns:
        Number of chunks indexed.
    """
    client = get_client()
    if config.COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION)
    collection = client.create_collection(
        name=config.COLLECTION,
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
            metadatas=[{"source": c["source"], "page": c["page"]} for c in part],
            embeddings=embeddings[i : i + batch],
        )
    return collection.count()


if __name__ == "__main__":
    from gbi_rag.ingest import chunk_pages, load_all

    pages = load_all()
    if not pages:
        raise SystemExit(f"No PDF text found in {config.RAW_DIR}. Add the GBI PDFs there first.")
    chunks = chunk_pages(pages)
    n = build_index(chunks)
    print(f"Indexed {n} chunks from {len(pages)} pages into '{config.COLLECTION}' at {config.CHROMA_DIR}")
