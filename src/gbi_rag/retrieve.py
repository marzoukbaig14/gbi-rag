"""Top-k similarity search over the Chroma index."""

from functools import lru_cache

from chromadb.api.models.Collection import Collection

from gbi_rag import config
from gbi_rag.index import get_client, get_embedder

# bge models are trained with this instruction on queries (never on documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

INDEX_HINT = "Build it with: uv run python -m gbi_rag.index"


class IndexNotReadyError(RuntimeError):
    """The Chroma collection is missing or empty."""


@lru_cache(maxsize=1)
def get_collection() -> Collection:
    """Open the collection once per process. Raises IndexNotReadyError if missing."""
    client = get_client()
    if config.COLLECTION not in [c.name for c in client.list_collections()]:
        raise IndexNotReadyError(
            f"Index '{config.COLLECTION}' not found in {config.CHROMA_DIR}. {INDEX_HINT}"
        )
    return client.get_collection(config.COLLECTION, embedding_function=None)


def embed_query(question: str) -> list[float]:
    """Embed a question with the bge query prefix, normalized like the documents."""
    vector = get_embedder().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    return vector.tolist()


def retrieve(question: str, k: int = config.TOP_K) -> list[dict]:
    """Return the k chunks most similar to the question, best first.

    Args:
        question: The user's question.
        k: Number of chunks to return.

    Returns:
        A list of dicts with keys text, source, page, and score, where score is
        cosine similarity (1 - cosine distance; higher is more similar).

    Raises:
        IndexNotReadyError: if the index has not been built or is empty.
    """
    collection = get_collection()
    if collection.count() == 0:
        raise IndexNotReadyError(f"Index '{config.COLLECTION}' is empty. {INDEX_HINT}")
    result = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "score": round(1 - dist, 4),
        }
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
