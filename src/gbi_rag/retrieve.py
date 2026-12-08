"""Top-k similarity search over the Chroma index, with v1 metadata boosts.

naive: plain cosine top-k.
v1: cosine over CANDIDATES nearest chunks, plus chunks fetched by metadata when the question
names a criterion number, re-scored with boosts (never filtered), then top-k. See ADR 0004.
"""

import re
from functools import lru_cache

from chromadb.api.models.Collection import Collection

from gbi_rag import config
from gbi_rag.index import get_client, get_embedder

# bge models are trained with this instruction on queries (never on documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

INDEX_HINT = "Build it with: uv run python -m gbi_rag.index"

# Boost weights, set before the eval runs (ADR 0004).
BOOST_EXACT = 0.15  # chunk is the named question or criterion
BOOST_RELATED = 0.08  # same credit group, or a sub-/parent criterion
BOOST_AREA = 0.03  # question names the chunk's assessment area
BOOST_FOCUS = 0.25  # UI picker: the picked question
BOOST_FOCUS_GROUP = 0.10  # UI picker: its credit group

# A credit group or question number: x.y.z with optional deeper parts and path letters.
CRITERION_RE = re.compile(r"(?<![\d.])([1-6]\.\d+\.\d+(?:[A-Z]|\.\d+|\.\d+[A-Z]+)*)(?![\d])")
GROUP_RE = re.compile(r"^\d+\.\d+\.\d+")
# Area names plus the data guide's routing terms (EPD/HPD/waste -> Materials, VOC/ventilation/lighting -> IE).
AREA_TERMS = {
    "Project Management": r"project management|\bOAC\b|environmental (?:policy|officer|management)|commissioning|smok",
    "Site": r"\bsite\b|stormwater|bicycle|\bbike|heat island|transit|landscap",
    "Energy": r"\benergy\b|\bEUI\b|renewable|energy model",
    "Water Efficiency": r"\bwater (?:use|efficiency|fixtures?|meter)|irrigation|plumbing",
    "Materials": r"\bmaterials?\b|\bEPDs?\b|\bHPDs?\b|\bwaste\b|life cycle|cradle",
    "Indoor Environment": r"indoor|\bVOCs?\b|ventilation|lighting|daylight|acoustic|thermal comfort|ceiling",
}


class IndexNotReadyError(RuntimeError):
    """The Chroma collection is missing or empty."""


@lru_cache(maxsize=4)
def get_collection(pipeline: str = config.PIPELINE) -> Collection:
    """Open a pipeline's collection once per process. Raises IndexNotReadyError if missing."""
    name = config.collection_name(pipeline)
    client = get_client()
    if name not in [c.name for c in client.list_collections()]:
        raise IndexNotReadyError(f"Index '{name}' not found in {config.CHROMA_DIR}. {INDEX_HINT}")
    return client.get_collection(name, embedding_function=None)


def embed_query(question: str) -> list[float]:
    """Embed a question with the bge query prefix, normalized like the documents."""
    vector = get_embedder().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    return vector.tolist()


def group_of(number: str) -> str:
    """Credit group of a question or criterion number: 2.2.1.5 -> 2.2.1, 1.3.1A.1 -> 1.3.1."""
    m = GROUP_RE.match(number)
    return m.group(0) if m else number


def named_criteria(question: str) -> list[str]:
    """Criterion or question numbers named in the question, e.g. ['2.2.1.5']."""
    return list(dict.fromkeys(CRITERION_RE.findall(question)))


def named_areas(question: str) -> set[str]:
    return {area for area, pattern in AREA_TERMS.items() if re.search(pattern, question, re.IGNORECASE)}


def _related(a: str, b: str) -> bool:
    """Same credit group, or one is a sub-criterion of the other."""
    return bool(a and b) and (group_of(a) == group_of(b) or a.startswith(b + ".") or b.startswith(a + "."))


def boost(meta: dict, numbers: list[str], areas: set[str], focus: str | None = None) -> float:
    """Metadata boost for one chunk (ADR 0004). Number boosts take the best match, not the sum."""
    ids = [x for x in (meta.get("question", ""), meta.get("criterion", "")) if x]
    b = 0.0
    for n in numbers:
        if n in ids:
            b = max(b, BOOST_EXACT)
        elif any(_related(n, x) for x in ids):
            b = max(b, BOOST_RELATED)
    if meta.get("assessment_area") in areas:
        b += BOOST_AREA
    if focus:
        if meta.get("question") == focus:
            b += BOOST_FOCUS
        elif any(group_of(x) == group_of(focus) for x in ids):
            b += BOOST_FOCUS_GROUP
    return round(b, 4)


def _ready(pipeline: str) -> Collection:
    collection = get_collection(pipeline)
    if collection.count() == 0:
        raise IndexNotReadyError(f"Index '{config.collection_name(pipeline)}' is empty. {INDEX_HINT}")
    return collection


def retrieve(question: str, k: int = config.TOP_K, pipeline: str = config.PIPELINE,
             focus: str | None = None) -> list[dict]:
    """Return the k best chunks for the question, best first.

    Args:
        question: The user's question.
        k: Number of chunks to return.
        pipeline: "v1" or "naive".
        focus: v1 only. A question number picked in the UI (e.g. "2.2.1.5") to boost.

    Returns:
        Dicts with the chunk's metadata plus id, text, cosine (similarity), boost, and
        score (cosine + boost; equal to cosine for naive).

    Raises:
        IndexNotReadyError: if the index has not been built or is empty.
    """
    collection = _ready(pipeline)
    qvec = embed_query(question)
    n = min(k if pipeline == "naive" else max(k, config.CANDIDATES), collection.count())
    result = collection.query(query_embeddings=[qvec], n_results=n,
                              include=["documents", "metadatas", "distances"])
    candidates = {
        cid: {**meta, "id": cid, "text": doc, "cosine": round(1 - dist, 4)}
        for cid, doc, meta, dist in zip(result["ids"][0], result["documents"][0],
                                        result["metadatas"][0], result["distances"][0])
    }
    if pipeline == "naive":
        out = list(candidates.values())
        for c in out:
            c.update(boost=0.0, score=c["cosine"])
        return out[:k]

    numbers = named_criteria(question)
    wanted = list(dict.fromkeys([*numbers, *map(group_of, numbers), *([focus, group_of(focus)] if focus else [])]))
    if wanted:
        where = {"$or": [{"question": {"$in": wanted}}, {"criterion": {"$in": wanted}}]}
        got = collection.get(where=where, include=["documents", "metadatas", "embeddings"])
        for cid, doc, meta, emb in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"]):
            if cid not in candidates:
                cos = float(sum(a * b for a, b in zip(qvec, emb)))
                candidates[cid] = {**meta, "id": cid, "text": doc, "cosine": round(cos, 4)}
    areas = named_areas(question)
    for c in candidates.values():
        c["boost"] = boost(c, numbers, areas, focus)
        c["score"] = round(c["cosine"] + c["boost"], 4)
    return sorted(candidates.values(), key=lambda c: -c["score"])[:k]


def criteria_questions(pipeline: str = "v1") -> list[dict]:
    """Every criteria question in the index, for the UI picker, sorted by number.

    Returns:
        Dicts with area, group (credit group number), group_title, question, text, points.
    """
    got = _ready(pipeline).get(where={"collection": "nc2021-criteria"}, include=["metadatas", "documents"])
    seen = {}
    for meta, doc in zip(got["metadatas"], got["documents"]):
        q = meta.get("question")
        if not q or q in seen:
            continue
        body = doc.split("\n\n", 1)[-1]
        fallback = " ".join(line for line in body.splitlines()[1:6] if line.strip())[:300]
        seen[q] = {
            "area": meta["assessment_area"],
            "group": meta["criterion"],
            "group_title": meta["title"].split(": ", 1)[-1],
            "question": q,
            "text": meta.get("question_text") or fallback,
            "points": meta.get("question_points", ""),
        }

    def key(item):
        return [int(p) if p.isdigit() else p for p in re.split(r"[.]", item["question"])]

    return sorted(seen.values(), key=lambda d: [str(x).zfill(4) for x in key(d)])
