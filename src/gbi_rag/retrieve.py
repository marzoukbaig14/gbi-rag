"""Top-k search over the Chroma index, with v1 hybrid ranking, boosts, a per-doc cap and a path filter.

naive: plain cosine top-k.
v1 (ADR 0004, 0005): the CANDIDATES nearest chunks by embedding, plus (HYBRID) the CANDIDATES best
by BM25 keyword score, plus chunks fetched by metadata for a named or focused criterion. The two
rankings are merged with reciprocal rank fusion, boosts are added, chunks from another path of a
focused question are dropped, and at most MAX_PER_DOC chunks per document make the top k.
"""

import math
import re
from collections import Counter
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
# Path letter of a question: 3.1.1B.1 -> B. Questions without a letter belong to every path.
PATH_RE = re.compile(r"^\d+\.\d+\.\d+([A-Z])")
# BM25 tokens: words and dotted numbers kept whole ("6.2.1", "90.1-2010" -> "90.1", "2010").
BM25_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
BM25_K1, BM25_B = 1.5, 0.75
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


def path_of(number: str) -> str:
    m = PATH_RE.match(number or "")
    return m.group(1) if m else ""


def other_path(meta: dict, number: str) -> bool:
    """True if the chunk is a question of a different path in the same credit group as number."""
    want, got = path_of(number), path_of(meta.get("question", ""))
    return bool(want and got and want != got and group_of(meta["question"]) == group_of(number))


def named_path(question: str, numbers: list[str]) -> str | None:
    """'Path B of 3.1.1' -> '3.1.1B' (a pseudo-number that other_path understands), else None."""
    m = re.search(r"\bpath ([A-Z])\b", question, re.IGNORECASE)
    return f"{group_of(numbers[0])}{m.group(1).upper()}" if m and numbers else None


def tokenize(text: str) -> list[str]:
    return BM25_TOKEN_RE.findall(text.lower())


class BM25:
    """Okapi BM25 over a fixed list of texts. Hand-rolled: about 1,000 chunks, built in well under a second."""

    def __init__(self, texts: list[str], k1: float = BM25_K1, b: float = BM25_B):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / max(1, len(self.lengths))
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in self.idf]
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out

    def top(self, query: str, n: int) -> list[int]:
        """Indexes of the n best-scoring texts (score > 0), best first."""
        scores = self.scores(query)
        return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])[:n]


@lru_cache(maxsize=4)
def keyword_index(pipeline: str) -> tuple[list[str], list[str], list[dict], BM25]:
    """(ids, texts, metadatas, BM25) for every chunk in the collection, loaded once per process."""
    got = _ready(pipeline).get(include=["documents", "metadatas"])
    return got["ids"], got["documents"], got["metadatas"], BM25(got["documents"])


def rrf(ranks: list[int | None], k: int) -> float:
    """Reciprocal rank fusion, scaled so rank 1 in every list is 1.0. None = not in that list."""
    return sum(1 / (k + r) for r in ranks if r) / (len(ranks) / (k + 1))


def question_ancestors(number: str) -> list[str]:
    """Parent questions of a sub-question, nearest first, down to question level: 1.2.1.1.2 -> [1.2.1.1]."""
    parts = number.split(".")
    return [".".join(parts[:i]) for i in range(len(parts) - 1, 3, -1)]


def pins(numbers: list[str], chunk_questions: set) -> set[str]:
    """Questions whose chunks are always kept: each named one, or (when a sub-question has no chunk of
    its own, because it is written inside its parent's) its nearest parent question that has one."""
    out = set()
    for n in numbers:
        out.add(n)
        if n not in chunk_questions:
            out.update(next(([p] for p in question_ancestors(n) if p in chunk_questions), []))
    return out


def cap_per_doc(chunks: list[dict], k: int, max_per_doc: int, pinned: set[str] = frozenset()) -> list[dict]:
    """Best-first top k with at most max_per_doc per doc_file; relaxed if too few docs to fill k.

    Chunks whose question number is in `pinned` (the question the user named or picked) are always
    in the top k and don't count toward their doc's limit (ADR 0005, 0006): the cap stops generic
    chunks of one doc crowding out others, and a named question's own chunk must never be dropped,
    even when its intro and guidance chunks score higher on similarity. The result keeps score order.
    """
    keep = [c for c in chunks if c.get("question") and c["question"] in pinned][:k]
    out, per_doc, rest = list(keep), Counter(), []
    for c in chunks:
        if len(out) >= k:
            break
        if any(c is x for x in keep):
            continue
        if per_doc[c.get("doc_file")] < max_per_doc:
            out.append(c)
            per_doc[c.get("doc_file")] += 1
        else:
            rest.append(c)
    out += rest[: k - len(out)]
    order = {id(c): i for i, c in enumerate(chunks)}
    return sorted(out, key=lambda c: order[id(c)])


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
        Dicts with the chunk's metadata plus id, text, cosine (similarity), dense_rank and
        keyword_rank (ranks in the candidate pool; keyword_rank None without a BM25 match), fused
        (RRF of the two ranks rescaled to the pool's cosine span when HYBRID, else cosine), boost,
        and score (fused + boost).

    Raises:
        IndexNotReadyError: if the index has not been built or is empty.
    """
    collection = _ready(pipeline)
    qvec = embed_query(question)
    n = min(k if pipeline == "naive" else max(k, config.CANDIDATES), collection.count())
    result = collection.query(query_embeddings=[qvec], n_results=n,
                              include=["documents", "metadatas", "distances", "embeddings"])
    candidates = {
        cid: {**meta, "id": cid, "text": doc, "cosine": round(1 - dist, 4), "dense_rank": rank}
        for rank, (cid, doc, meta, dist) in enumerate(zip(result["ids"][0], result["documents"][0],
                                                          result["metadatas"][0], result["distances"][0]), 1)
    }
    if pipeline == "naive":
        out = list(candidates.values())
        for c in out:
            c.update(boost=0.0, fused=c["cosine"], score=c["cosine"], keyword_rank=None)
        return out[:k]

    def add(cid, doc, meta, emb=None):
        if cid not in candidates:
            cos = float(sum(a * b for a, b in zip(qvec, emb))) if emb is not None else None
            candidates[cid] = {**meta, "id": cid, "text": doc, "cosine": cos, "dense_rank": None}

    numbers = named_criteria(question)
    parents = [p for n in numbers for p in question_ancestors(n)]
    wanted = list(dict.fromkeys([*numbers, *parents, *map(group_of, numbers),
                                 *([focus, group_of(focus)] if focus else [])]))
    if wanted:
        where = {"$or": [{"question": {"$in": wanted}}, {"criterion": {"$in": wanted}}]}
        got = collection.get(where=where, include=["documents", "metadatas", "embeddings"])
        for cid, doc, meta, emb in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"]):
            add(cid, doc, meta, emb)
    keyword_scores = {}
    if config.HYBRID:
        ids, docs, metas, bm25 = keyword_index(pipeline)
        scores = bm25.scores(question)
        for i in sorted((i for i, x in enumerate(scores) if x > 0), key=lambda i: -scores[i])[:config.CANDIDATES]:
            add(ids[i], docs[i], metas[i])
        keyword_scores = {cid: x for cid, x in zip(ids, scores) if x > 0}
    missing = [cid for cid, c in candidates.items() if c["cosine"] is None]
    if missing:  # keyword-only candidates: fetch their vectors for a cosine (used by the evidence check)
        got = collection.get(ids=missing, include=["embeddings"])
        for cid, emb in zip(got["ids"], got["embeddings"]):
            candidates[cid]["cosine"] = float(sum(a * b for a, b in zip(qvec, emb)))

    # Ranks are taken over the whole candidate pool, so a chunk fetched by metadata or by one
    # signal still has a rank in the other.
    pool = list(candidates.values())
    dense_ranks = {c["id"]: r for r, c in enumerate(sorted(pool, key=lambda c: -c["cosine"]), 1)}
    keyword_ranks = {c["id"]: r for r, c in enumerate(sorted(
        (c for c in pool if c["id"] in keyword_scores), key=lambda c: -keyword_scores[c["id"]]), 1)}
    areas = named_areas(question)
    path_target = focus or next((x for x in numbers if path_of(x)), None) or named_path(question, numbers)
    for c in pool:
        c["dense_rank"] = dense_ranks[c["id"]]
        c["keyword_rank"] = keyword_ranks.get(c["id"])
        c["fused"] = rrf([c["dense_rank"], c["keyword_rank"]], config.RRF_K) if config.HYBRID else c["cosine"]
    if config.HYBRID:
        # Rescale the fused score onto the pool's cosine span, so the boost weights (set in cosine
        # units in ADR 0004) keep their size relative to the spread of scores.
        lo_c, hi_c = min(c["cosine"] for c in pool), max(c["cosine"] for c in pool)
        lo_f, hi_f = min(c["fused"] for c in pool), max(c["fused"] for c in pool)
        for c in pool:
            c["fused"] = lo_c + (hi_c - lo_c) * ((c["fused"] - lo_f) / (hi_f - lo_f) if hi_f > lo_f else 1.0)
    for c in pool:
        c["cosine"] = round(c["cosine"], 4)
        c["fused"] = round(c["fused"], 4)
        c["boost"] = boost(c, numbers, areas, focus)
        c["score"] = round(c["fused"] + c["boost"], 4)
    ranked = sorted(candidates.values(), key=lambda c: -c["score"])
    if path_target:
        same_path = [c for c in ranked if not other_path(c, path_target)]
        ranked = same_path or ranked
    pinned = pins([*numbers, *([focus] if focus else [])], {c.get("question") for c in ranked})
    return cap_per_doc(ranked, k, config.MAX_PER_DOC, pinned)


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
