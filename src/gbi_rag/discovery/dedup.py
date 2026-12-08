"""Find exact duplicates, near-duplicates or versions, and dated series.

- exact: same sha256.
- near: different bytes but nearly identical text, or very similar titles plus heavily
  overlapping text (word 5-gram shingles). Treated as versions of one document. Text
  overlap alone is not enough: documents from one template (for example two EPDs from
  the same manufacturer) share most of their wording but are different products.
- series: very similar titles, different dates, little shared text (for example a
  monthly update deck). Not duplicates: each is correct for its date, so all are kept.

In each exact/near group one file is canonical: the newest by a reliable date (header or
file metadata, not a date guessed from the text), then the one from the largest bundle
(the combined zip), then the longest text, then the shortest path.
"""

import re
from collections import Counter, defaultdict

SHINGLE = 5
MIN_WORDS = 50
NEAR_IDENTICAL = 0.9  # Jaccard at which text alone makes two files versions of one doc
NEAR_JACCARD = 0.5  # with similar titles
NEAR_CONTAINMENT = 0.85  # with similar titles: the smaller doc is mostly inside the larger
TITLE_SIM = 0.8

MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}
STOP = {"and", "of", "the", "for", "in", "on", "to", "a", "an", "with", "or", "by"}


def shingles(text: str, n: int = SHINGLE) -> set[int]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(" ".join(words[i : i + n])) for i in range(max(0, len(words) - n + 1))}


def overlap(a: set, b: set) -> tuple[float, float]:
    """(Jaccard, containment of the smaller set in the larger)."""
    if not a or not b:
        return 0.0, 0.0
    inter = len(a & b)
    return inter / len(a | b), inter / min(len(a), len(b))


def title_tokens(titles: list[str]) -> list[set[str]]:
    """Distinctive title words: no dates, stop words, or words common to many titles.

    Product numbers (3+ digits, not years) are kept, so "ProMar 200" and "ProMar 400" differ.
    """
    raw = [
        {
            w for w in re.findall(r"[a-z0-9]+", t.lower())
            if w not in MONTHS and w not in STOP
            and (w.isalpha() and len(w) > 1 or w.isdigit() and len(w) >= 3 and not re.fullmatch(r"(19|20)\d\d", w))
        }
        for t in titles
    ]
    if len(raw) >= 8:
        df = Counter(w for toks in raw for w in toks)
        common = {w for w, c in df.items() if c > 0.25 * len(raw)}
        raw = [toks - common for toks in raw]
    return raw


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _rank_key(d: dict):
    return (d.get("rank_date") or "", d.get("bundle_size", 0), len(d.get("text", "")), -len(d["path"]), d["path"])


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def find_duplicates(docs: list[dict]) -> dict[str, dict]:
    """Group duplicates and series.

    Args:
        docs: dicts with keys path, sha256, text, title, date (any date found, used for
            series), rank_date (reliable date only, used to pick the newest), bundle_size.

    Returns:
        {path: {dup_kind, dup_group, is_canonical, duplicate_of, series_group, similarity}}.
        dup_kind is '' (unique), 'exact', or 'near'; is_canonical is True for unique
        files and for the kept copy of each group.
    """
    result = {
        d["path"]: {"dup_kind": "", "dup_group": "", "is_canonical": True, "duplicate_of": "",
                    "series_group": "", "similarity": ""}
        for d in docs
    }
    by_sha = defaultdict(list)
    for d in docs:
        by_sha[d["sha256"]].append(d)
    # One representative per distinct content; near-dup and series checks run on these.
    reps = [max(group, key=_rank_key) for group in by_sha.values()]
    reps.sort(key=lambda d: d["path"])
    sh = {d["sha256"]: shingles(d["text"]) for d in reps}
    words = {d["sha256"]: len(re.findall(r"[a-z0-9]+", d["text"].lower())) for d in reps}
    toks = dict(zip((d["sha256"] for d in reps), title_tokens([d["title"] for d in reps])))

    uf = _UnionFind()
    series_uf = _UnionFind()
    sims = {}
    for i, a in enumerate(reps):
        for b in reps[i + 1 :]:
            sa, sb = a["sha256"], b["sha256"]
            if min(words[sa], words[sb]) < MIN_WORDS:
                continue
            jac, cont = overlap(sh[sa], sh[sb])
            tsim = _jaccard(toks[sa], toks[sb])
            near = jac >= NEAR_IDENTICAL or (tsim >= TITLE_SIM and (jac >= NEAR_JACCARD or cont >= NEAR_CONTAINMENT))
            if near:
                uf.union(sa, sb)
                sims[(sa, sb)] = sims[(sb, sa)] = f"jaccard={jac:.2f} containment={cont:.2f}"
            elif tsim >= TITLE_SIM and a.get("date") and b.get("date") and a["date"] != b["date"]:
                series_uf.union(sa, sb)

    near_groups = defaultdict(list)
    for d in reps:
        near_groups[uf.find(d["sha256"])].append(d)
    series_groups = defaultdict(list)
    for d in reps:
        series_groups[series_uf.find(d["sha256"])].append(d["sha256"])

    group_no = 0
    for members in sorted(near_groups.values(), key=lambda m: min(d["path"] for d in m)):
        all_files = [f for rep in members for f in by_sha[rep["sha256"]]]
        if len(all_files) < 2:
            continue
        group_no += 1
        gid = f"D{group_no:02d}"
        keep_rep = max(members, key=_rank_key)
        keep = keep_rep["path"]
        for f in all_files:
            r = result[f["path"]]
            r["dup_group"] = gid
            if f["path"] == keep:
                r["dup_kind"] = "exact" if len(by_sha[f["sha256"]]) > 1 else "near"
                continue
            r["is_canonical"] = False
            r["duplicate_of"] = keep
            if f["sha256"] == keep_rep["sha256"]:
                r["dup_kind"] = "exact"
            else:
                r["dup_kind"] = "near"
                r["similarity"] = sims.get((f["sha256"], keep_rep["sha256"]), "same group (transitive)")

    series_no = 0
    for members in sorted(series_groups.values(), key=lambda m: min(by_sha[s][0]["path"] for s in m)):
        if len(members) < 2:
            continue
        series_no += 1
        for s in members:
            for f in by_sha[s]:
                result[f["path"]]["series_group"] = f"S{series_no:02d}"
    return result
