"""The NC 2021 questionnaire, parsed from the manual's criteria docs (ADR 0006).

Each credit-group doc has `###` questions and `####` sub-questions. A scored item ends with a
`Scoring:` line that lists its answer options with points and the points it makes applicable:

    Scoring: Yes = 10 (max 10); No = 0 (max 10); N/A = 0 (max 0)

Some use a table form instead ("Scoring: Score Points | <label> | 3 | 3 | ..."), which may wrap
onto the following lines. A line "Criterion only visible if X is answered with "<option>"" just
before a heading makes that heading (and its sub-questions) conditional. X is either a question or
a credit group whose path selector is a Scoring line before its first question (3.1.1: Path A/B/C).

Scoring (estimate, see ADR 0006): a picked option earns its points and makes its `max` applicable.
N/A carries max 0, so it removes the item from the denominator, as the manual describes. Hidden
items count for nothing. Unanswered visible items are applicable with 0 points earned.

No LLM is used here, and nothing here is indexed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from gbi_rag import config, textfix

HEADING_RE = re.compile(r"^(#{3,4})\s+(\d+(?:\.\d+[A-Z]?)*(?:\.\d+)*)\b(.*)$")
CONDITION_RE = re.compile(r"only visible if\s+([\d.]+[A-Z]?(?:\.\d+)*)\s+is answered with\s+[\"“]([^\"”]*)", re.I)
PAIR_RE = re.compile(r"\s*(.+?)\s*=\s*(-?\d+(?:\.\d+)?)\s*\(max\s*(\d+(?:\.\d+)?)\)\s*")
BULLET_RE = re.compile(r"^•\s*(.+?)\s*\((\d+)\s*points?\)\s*$")
INT_RE = re.compile(r"^\d+$")
PRIVATE_USE_RE = re.compile("[\ue000-\uf8ff]")  # PDF symbol-font glyphs with no meaning in text
QUESTION_LIST_RE = re.compile(r"^- \*\*(\d[\w.]*):\*\*\s*(.+)$")
FRONT_FIELD_RE = re.compile(r'^(\w+):\s*"?(.*?)"?\s*$')

# Achievement levels: share of applicable points (ADR 0006). 35%, 70% and 85% are stated in the
# corpus; 55% is GBI's published boundary for Two Green Globes (Table 1 was lost in extraction).
LEVELS = [(85.0, "Four Green Globes"), (70.0, "Three Green Globes"), (55.0, "Two Green Globes"),
          (35.0, "One Green Globes")]
NOT_CERTIFIED = "Below certification (under 35%)"
AREA_ORDER = ["Project Management", "Site", "Energy", "Water Efficiency", "Materials", "Indoor Environment"]


@dataclass(frozen=True)
class Option:
    label: str
    points: float
    max: float

    @property
    def is_na(self) -> bool:
        return self.max == 0 and self.label.strip().upper().startswith("N/A")


@dataclass
class Item:
    number: str
    level: int  # 3 = question (###), 4 = sub-question (####)
    group: str
    area: str
    text: str
    options: list[Option] = field(default_factory=list)
    condition: tuple[str, str] | None = None  # (question or group number, option text as written)
    parent: str | None = None
    guidance: str = ""
    recommended: list[str] = field(default_factory=list)
    doc_file: str = ""
    manual_max: float | None = None  # options couldn't be parsed: points are typed in, up to this
    real_heading: bool = True
    is_container: bool = False

    @property
    def scored(self) -> bool:
        return bool(self.options) or self.manual_max is not None

    @property
    def flagged(self) -> bool:
        """The converted text lost this question's real number (see parse_doc)."""
        return "~" in self.number

    @property
    def max_points(self) -> float:
        if self.options:
            return max(o.max for o in self.options)
        return self.manual_max or 0.0


@dataclass
class Group:
    number: str
    title: str
    area: str
    points_available: float
    doc_file: str
    selector: list[Option] = field(default_factory=list)  # path choice, e.g. 3.1.1 Path A/B/C
    selector_condition: tuple[str, str] | None = None
    items: list[Item] = field(default_factory=list)
    linked_docs: list[str] = field(default_factory=list)
    linked_missing: list[str] = field(default_factory=list)


@dataclass
class Questionnaire:
    groups: dict[str, Group]
    items: dict[str, Item]
    sections: dict[str, tuple[str, float]] = field(default_factory=dict)  # "3.3" -> (title, max), Table 3

    @property
    def total_points(self) -> float:
        return sum(m for _, m in self.sections.values()) or sum(g.points_available for g in self.groups.values())

    def areas(self) -> list[str]:
        seen = list(dict.fromkeys(g.area for g in self.groups.values()))
        return sorted(seen, key=lambda a: AREA_ORDER.index(a) if a in AREA_ORDER else 99)

    def groups_in(self, area: str) -> list[Group]:
        return [g for g in self.groups.values() if g.area == area]

    def choices(self, ref: str) -> list[Option]:
        """Answer options of a question, or the path selector of a group."""
        if ref in self.items:
            return self.items[ref].options
        return self.groups[ref].selector if ref in self.groups else []


# --- parsing ---


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9%≥≤<>]+", "", text.lower())


def match_option(written: str, options: list[Option]) -> Option | None:
    """The option a condition refers to. Condition text is often cut at a line break or written
    with different dashes, so match on normalized text: an exact or prefix match, then the
    "Path X" / "4.4.1.2C" letter, then the longest common prefix (at least 6 characters)."""
    w = _norm(written)
    if not w or not options:
        return None
    for o in options:
        n = _norm(o.label)
        if n == w or n.startswith(w) or w.startswith(n):
            return o
    m = re.match(r"(?:[\d.]+)?\s*(?:path\s+)?([A-Z])\b[:\s]", written.strip(), re.I)
    letter = m.group(1).upper() if m else None
    if letter and re.search(r"path\s+[A-Z]\b|^[\d.]+[A-Z]\b", written.strip(), re.I):
        hits = [o for o in options if re.search(rf"(?:path\s+{letter}\b|^[\d.]+{letter}\b)", o.label.strip(), re.I)]
        if len(hits) == 1:
            return hits[0]

    def common(a: str, b: str) -> int:
        i = 0
        while i < min(len(a), len(b)) and a[i] == b[i]:
            i += 1
        return i

    best = max(options, key=lambda o: common(_norm(o.label), w))
    return best if common(_norm(best.label), w) >= 6 else None


EMBEDDED_CONDITION_RE = re.compile(r"\|?\s*Criterion only visible if.*$", re.I)


def parse_scoring(lines: list[str]) -> list[Option]:
    """Options from a Scoring block: `label = p (max m); ...` or a `Score Points | label | p | m` table."""
    lines = [EMBEDDED_CONDITION_RE.sub("", x).strip() for x in lines]
    lines = [x for x in lines if x]
    if not lines:
        return []
    first = lines[0].removeprefix("Scoring:").strip()
    if "(max" in first:
        joined = " ".join([first, *[x for x in lines[1:] if "(max" in x or x.startswith(";")]])
        return [Option(m.group(1).strip(" ;|"), float(m.group(2)), float(m.group(3)))
                for m in PAIR_RE.finditer(joined.replace(";", " ; ")) if m.group(1).strip(" ;|")]
    tokens = [t.strip() for line in [first, *lines[1:]] for t in line.split("|") if t.strip()]
    if tokens and tokens[0] in ("Score Points", "Score  Points"):
        tokens = tokens[1:]
    # Table form without a header: "Yes | 2 | 2 | No | 0 | 2" or "0 | 0 | 5 | 1 | 1 | 5" (label, points, max).
    if tokens and len(tokens) % 3 == 0 and all(INT_RE.match(tokens[i + 1]) and INT_RE.match(tokens[i + 2])
                                               for i in range(0, len(tokens), 3)):
        return [Option(tokens[i], float(tokens[i + 1]), float(tokens[i + 2])) for i in range(0, len(tokens), 3)]
    out, label = [], []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if INT_RE.match(t) and i + 1 < len(tokens) and INT_RE.match(tokens[i + 1]) and label:
            out.append(Option(" ".join(label), float(t), float(tokens[i + 1])))
            label, i = [], i + 2
            continue
        label.append(t)
        i += 1
    return out


def _bullet_options(body: list[str]) -> list[Option]:
    """Fallback: '• Yes (2 points)' bullets in the question text. Max is the best option's points."""
    joined, rows = " ".join(body), []
    for m in re.finditer(r"•\s*([^•]+?)\s*\((\d+)\s*points?\)", joined):
        rows.append((m.group(1).strip(), float(m.group(2))))
    if not rows:
        return []
    top = max(p for _, p in rows)
    opts = [Option(lbl, p, top) for lbl, p in rows]
    if re.search(r"•\s*N/A\b", joined):
        opts.append(Option("N/A", 0.0, 0.0))
    return opts


def clean_question_text(text: str) -> str:
    """Question text without the option bullets and scoring line the conversion left in it."""
    text = PRIVATE_USE_RE.sub("", text)
    text = re.split(r"\bScoring:", text)[0]
    text = re.sub(r"•\s*[^•]{1,80}?\(\d+\s*points?\)", " ", text)
    text = re.sub(r"•\s*N/A\b", " ", text)
    return re.sub(r"\s+", " ", text).strip(" •")


def _front_matter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    meta = {}
    for line in text[3:end].splitlines():
        m = FRONT_FIELD_RE.match(line)
        if m:
            meta[m.group(1)] = m.group(2)
    return meta, text[end + 4:]


def _section_parts(lines: list[str]) -> dict:
    """Split one heading's lines into text, guidance, recommended docs and the scoring block."""
    text, guidance, recommended, scoring = [], [], [], []
    mode = "text"
    for line in lines:
        s = line.strip()
        if CONDITION_RE.search(s) and not s.startswith("Scoring:"):
            continue
        if s.startswith("Scoring:"):
            mode = "scoring"
            scoring.append(s)
            continue
        if mode == "scoring":
            if s:
                scoring.append(s)
            continue
        if s in ("**Assessment Guidance**",):
            mode = "guidance"
            continue
        if s in ("**References**",):
            mode = "refs"
            continue
        if s.startswith("Recommended Documents") or s.startswith("Recommended Documentation"):
            mode = "recommended"
            continue
        if mode == "text":
            text.append(s)
        elif mode == "guidance":
            guidance.append(s)
        elif mode == "recommended" and s:
            if s.startswith("•"):
                recommended.append(s.lstrip("• ").strip())
            elif recommended:
                recommended[-1] += " " + s
    return {"text": text, "guidance": guidance, "recommended": recommended, "scoring": scoring}


def parse_doc(text: str, doc_file: str = "") -> Group | None:
    """One credit-group doc -> Group with its items. Returns None for docs without a criterion."""
    meta, body = _front_matter(text)
    number = meta.get("green_globes_criterion", "")
    if not re.fullmatch(r"\d+\.\d+\.\d+", number or ""):
        return None
    body = textfix.clean(body)
    title = re.sub(r"^Green Globes NC 2021 criteria [\d.]+:\s*", "", meta.get("title", ""))
    area = meta.get("assessment_area", "")
    try:
        points = float(meta.get("points_available") or 0)
    except ValueError:
        points = 0.0
    group = Group(number, title, area, points, doc_file)

    from gbi_rag.ingest import linked_project_docs

    group.linked_docs, group.linked_missing = linked_project_docs(body)
    listed = {}
    for line in body.splitlines():
        m = QUESTION_LIST_RE.match(line.strip())
        if m:
            listed[m.group(1)] = m.group(2).strip()

    lines = body.splitlines()
    start = next((i for i, x in enumerate(lines) if x.startswith("## Criteria text")), 0)
    sections, current, pending = [], {"heading": None, "lines": []}, None
    for line in lines[start:]:
        h = HEADING_RE.match(line.strip())
        if h:
            sections.append(current)
            current = {"heading": h, "lines": []}
            continue
        current["lines"].append(line)
    sections.append(current)

    # A condition line belongs to the heading that follows it.
    for i, sec in enumerate(sections):
        # The condition is near the end of the section and may wrap onto the next line.
        tail = "\n".join([x for x in sec["lines"] if x.strip()][-4:])
        matches = list(CONDITION_RE.finditer(tail))
        cond = None
        if matches:
            m = matches[-1]
            cond = (m.group(1).rstrip("."), re.sub(r"[\s|]+", " ", m.group(2)).strip())
        sec["next_condition"] = cond

    preamble = _section_parts(sections[0]["lines"])
    pre_options = parse_scoring(preamble["scoring"]) if preamble["scoring"] else []
    if pre_options and all(_path_letter(o.label) for o in pre_options):
        group.selector = pre_options
    elif pre_options:
        # Scoring before the first heading that isn't a path choice: the group's first question lost
        # its heading (5.6.2.1). Recreate it; its sub-questions attach to it by number.
        num = f"{number}.1"
        group.items.append(Item(number=num, level=3, group=number, area=area, doc_file=doc_file,
                                text=listed.get(num) or next(iter(listed.values()), title), options=pre_options,
                                guidance=re.sub(r"\s+", " ", " ".join(preamble["guidance"])).strip(),
                                recommended=preamble["recommended"]))
    # A condition before the group's own selector applies to the whole group (rare).
    parents: dict[int, str] = {}
    for i, sec in enumerate(sections[1:], start=1):
        h = sec["heading"]
        level, num = len(h.group(1)), h.group(2)
        own_condition = None
        if not num.startswith(number):
            # A heading made from a cross-reference to another group's number:
            # keep its question under this group and take the condition written inside it.
            num = f"{number}~{num}"
            m = CONDITION_RE.search("\n".join(sec["lines"]))
            own_condition = (m.group(1).rstrip("."), re.sub(r"[\s|]+", " ", m.group(2)).strip()) if m else None
        parts = _section_parts(sec["lines"])
        q_text = listed.get(num) or " ".join(x for x in parts["text"] if x).strip()
        q_text = clean_question_text(q_text)
        options = parse_scoring(parts["scoring"]) if parts["scoring"] else []
        options = [o for o in options if o.label]
        if points and any(o.max > points or o.points > o.max for o in options):
            options = []  # garbled table: fall back to the bullets
        if not options:
            options = [o for o in _bullet_options(parts["text"]) if not points or o.max <= points]
        item = Item(number=num, level=level, group=number, area=area, text=q_text, options=options,
                    condition=sections[i - 1].get("next_condition") or own_condition, doc_file=doc_file,
                    guidance=re.sub(r"\s+", " ", " ".join(parts["guidance"])).strip(),
                    recommended=parts["recommended"])
        if level == 4:
            item.parent = parents.get(3)
        else:
            parents[3] = num
        item.real_heading = "(ANSI" in h.group(3)
        group.items.append(item)
    # Garbled path headings can repeat a number; keep the real heading ("(ANSI #...)") when there is one.
    seen: dict[str, Item] = {}
    for it in group.items:
        old = seen.get(it.number)
        if old is None or (getattr(it, "real_heading", False) and not getattr(old, "real_heading", False)):
            seen[it.number] = it
    group.items = [it for it in group.items if seen[it.number] is it]
    _link_parents(group)
    return group


def _link_parents(group: Group) -> None:
    """Parent links by number, and containers (questions whose sub-questions carry the points)."""
    numbers = [i.number for i in group.items]
    for i in group.items:  # sub-questions written as ### (1.3.1B.1A under 1.3.1B.1) still have a parent
        if not i.parent:
            i.parent = next((n for n in sorted(numbers, key=len, reverse=True)
                             if n != i.number and is_child(i.number, n)), None)
    for i in group.items:
        kids = [k for k in group.items if k.number != i.number and is_child(k.number, i.number)]
        if any(k.options for k in kids) and not any(o.max for o in i.options):
            i.options = []  # a container: its sub-questions carry the points
        i.is_container = bool(kids)


def _fill_manual_max(q: "Questionnaire", group: Group) -> None:
    """Questions whose scoring didn't survive conversion are typed in (points, not options).

    A candidate is a question with no options and no scored sub-questions. The points the parsed
    items can't reach (header total minus the best path's parsed total) are split evenly among them.
    """
    def has_scored_kids(i: Item) -> bool:
        return any(k.options for k in group.items if k.number != i.number and is_child(k.number, i.number))
    missing = [i for i in group.items if not i.options and not i.parent and not has_scored_kids(i)
               and not i.condition and i.text]
    if not missing:
        return
    leftover = max(group.points_available - max_for_group(q, group), 0.0)
    if leftover:
        for i in missing:
            i.manual_max = round(leftover / len(missing), 1)


def is_child(number: str, parent: str) -> bool:
    """3.1.1C.1.2 and 1.3.1B.1A are children of 3.1.1C.1 and 1.3.1B.1; 2.2.1.10 is not a child of 2.2.1.1."""
    return number.startswith(parent) and bool(re.match(r"^(\.\d|[A-Z])", number[len(parent):]))


def _has_scoring_hint(item: Item) -> bool:
    return "point" in item.text.lower() or bool(item.recommended)


# --- loading ---


@lru_cache(maxsize=1)
def load(sorted_dir: str | None = None) -> Questionnaire:
    """Parse every NC 2021 credit-group doc under data/sorted (cached per process)."""
    root = Path(sorted_dir) if sorted_dir else config.SORTED_DIR
    groups, items = {}, {}
    for path in sorted(root.glob("nc/technical-reference-manual/*.md")):
        g = parse_doc(path.read_text(), path.name)
        if g:
            groups[g.number] = g
    ordered = dict(sorted(groups.items(), key=lambda kv: [int(x) for x in kv[0].split(".")]))
    for g in ordered.values():
        for it in g.items:
            items.setdefault(it.number, it)
    overview = next(root.glob("nc/technical-reference-manual/*overview*point-allocation*.md"), None)
    q = Questionnaire(ordered, items, parse_section_caps(overview.read_text()) if overview else {})
    _link_choices(q)
    for g in q.groups.values():
        _fill_manual_max(q, g)
    return q


def parse_section_caps(text: str) -> dict[str, tuple[str, float]]:
    """Section maxima from the overview's Table 3: Green Globes ID, ANSI ID, title, max points.

    Three sections cap their credit groups below the sum of the groups' own totals (3.3, 4.1, 5.5);
    the 37 sections add up to the 1,000-point scale.
    """
    text = textfix.clean(text)
    start = text.find("Table 3")
    if start < 0:
        return {}
    toks = [x.strip() for x in text[start:start + 15000].splitlines() if x.strip()]
    caps: dict[str, tuple[str, float]] = {}
    for j in range(len(toks) - 3):
        if re.fullmatch(r"\d\.\d", toks[j]) and re.fullmatch(r"\d{1,2}\.\d", toks[j + 1]):
            k = j + 2
            while k < len(toks) and not re.fullmatch(r"\d+", toks[k]):
                k += 1
            if k < len(toks):
                caps.setdefault(toks[j], (" ".join(toks[j + 2:k]), float(toks[k])))
    return caps


PATH_LABEL_RE = re.compile(r"^(?:[\d.]+)?\s*Path\s+([A-Z])\b", re.I)


def _path_letter(text: str) -> str | None:
    m = PATH_LABEL_RE.match(text.strip()) or re.match(r"^[\d.]+([A-Z])\b", text.strip())
    return m.group(1).upper() if m else None


def _link_choices(q: Questionnaire) -> None:
    """Make every condition's target answerable (the converted text loses some selectors).

    1. A "Path A ... ; Path B ..." scoring line found under a path sub-heading (2.1.2.3B) belongs
       to the base question (2.1.2.3): move it.
    2. A target with no options gets its choices from the condition texts that refer to it, as
       0-point options. If the target question itself is missing (its heading was lost), it is
       created in its group, before the first item that depends on it.
    """
    for it in list(q.items.values()):
        base = it.number[:-1] if re.search(r"\d[A-Z]$", it.number) else None
        if base and it.options and all(_path_letter(o.label) for o in it.options):
            target = q.items.get(base)
            if target is not None and not target.options:
                target.options, it.options = it.options, []
            elif base in q.groups and not q.groups[base].selector:
                q.groups[base].selector, it.options = it.options, []
            elif target is None and base not in q.groups:
                it.options = []  # the base question was lost; it is rebuilt from its conditions below
    refs: dict[str, list[str]] = {}
    for it in q.items.values():
        if it.condition:
            refs.setdefault(it.condition[0], []).append(it.condition[1])
    for ref, written in refs.items():
        if q.choices(ref):
            continue
        labels: list[str] = []
        for w in written:
            if not any(_norm(x).startswith(_norm(w)) or _norm(w).startswith(_norm(x)) for x in labels):
                labels.append(w)
        options = [Option(lbl, 0.0, 0.0) for lbl in labels]
        if ref in q.groups:
            q.groups[ref].selector = options
            continue
        if ref in q.items:
            q.items[ref].options = options
            continue
        group_no = ".".join(ref.split(".")[:3])
        group = q.groups.get(group_no)
        if not group:
            continue
        synthetic = Item(number=ref, level=3, group=group_no, area=group.area, doc_file=group.doc_file,
                         text=f"Which path applies to {ref}?", options=options)
        first = next((i for i, x in enumerate(group.items) if x.condition and x.condition[0] == ref), len(group.items))
        group.items.insert(first, synthetic)
        q.items = {**{k: v for k, v in q.items.items()}, ref: synthetic}


# --- visibility and scoring ---


def condition_met(q: Questionnaire, cond: tuple[str, str] | None, answers: dict[str, str]) -> bool:
    if not cond:
        return True
    ref, written = cond
    picked = answers.get(ref)
    if not picked:
        return False
    target = match_option(written, q.choices(ref))
    if target is None:  # the condition names an option we can't find: show the item rather than hide it
        return True
    return _norm(picked) == _norm(target.label)


def visible(q: Questionnaire, item: Item, answers: dict[str, str]) -> bool:
    """An item is visible when its own condition, its parent's and its group's are met."""
    if not condition_met(q, item.condition, answers):
        return False
    if item.parent and item.parent in q.items and not visible(q, q.items[item.parent], answers):
        return False
    group = q.groups.get(item.group)
    return not (group and group.selector_condition and not condition_met(q, group.selector_condition, answers))


def picked_option(item: Item, answer: str | float | None) -> Option | None:
    if answer is None or answer == "":
        return None
    if item.options:
        return next((o for o in item.options if o.label == answer), None)
    try:
        pts = float(answer)
    except (TypeError, ValueError):
        return None
    return Option(str(answer), min(pts, item.max_points), item.max_points)


@dataclass
class Score:
    earned: float = 0.0
    applicable: float = 0.0
    answered_applicable: float = 0.0  # applicable points of answered items only
    answered: int = 0
    visible: int = 0

    @property
    def percent(self) -> float:
        return round(100 * self.earned / self.applicable, 1) if self.applicable else 0.0

    @property
    def answered_percent(self) -> float:
        return round(100 * self.earned / self.answered_applicable, 1) if self.answered_applicable else 0.0

    def add(self, other: "Score") -> None:
        self.earned += other.earned
        self.applicable += other.applicable
        self.answered_applicable += other.answered_applicable
        self.answered += other.answered
        self.visible += other.visible


def rating(percent: float) -> str:
    return next((name for floor, name in LEVELS if percent >= floor), NOT_CERTIFIED)


def score_item(q: Questionnaire, item: Item, answers: dict) -> Score:
    s = Score()
    if not item.scored or not visible(q, item, answers):
        return s
    s.visible = 1
    opt = picked_option(item, answers.get(item.number))
    if opt is None:
        s.applicable = item.max_points
        return s
    s.answered = 1
    s.earned, s.applicable, s.answered_applicable = opt.points, opt.max, opt.max
    return s


def selectors_open(q: Questionnaire, group: Group, answers: dict) -> list[str]:
    """Path choices of this group that are visible but not picked yet."""
    out = [group.number] if group.selector and not answers.get(group.number) else []
    for it in group.items:
        if it.options and not answers.get(it.number) and visible(q, it, answers) and any(
                d.condition and d.condition[0] == it.number for d in group.items):
            out.append(it.number)
    return out


def score_group(q: Questionnaire, group: Group, answers: dict) -> Score:
    """Points for one credit group (ADR 0006).

    - Each visible item adds its picked option (earned points, applicable max) or, unanswered,
      its max as applicable with nothing earned. A picked group path selector adds its own option.
    - Applicable is capped at the header's points_available; earned is capped at applicable.
    - While a path choice is still open, the group's applicable is its header total: every path
      is still possible, so nothing is taken out of the denominator yet.
    """
    total = Score()
    for item in group.items:
        total.add(score_item(q, item, answers))
    sel = picked_option(Item("", 3, group.number, group.area, "", options=group.selector),
                        answers.get(group.number)) if group.selector else None
    if sel:
        total.earned += sel.points
        total.applicable += sel.max
        total.answered_applicable += sel.max
    cap = group.points_available or total.applicable
    if selectors_open(q, group, answers):
        total.applicable = cap
    total.applicable = min(total.applicable, cap)
    total.answered_applicable = min(total.answered_applicable, cap)
    total.earned = min(total.earned, total.applicable)
    return total


def score(q: Questionnaire, answers: dict) -> dict:
    """{"areas": {area: Score}, "total": Score, "rating": str, "answered_rating": str}."""
    areas = {a: Score() for a in q.areas()}
    sections: dict[str, tuple[str, Score]] = {}
    for g in q.groups.values():
        sec = ".".join(g.number.split(".")[:2])
        sections.setdefault(sec, (g.area, Score()))[1].add(score_group(q, g, answers))
    for sec, (area, s) in sections.items():
        cap = q.sections.get(sec, ("", 0.0))[1]
        if cap:  # Table 3 section maximum (ADR 0006, assumption 7)
            s.applicable = min(s.applicable, cap)
            s.answered_applicable = min(s.answered_applicable, cap)
            s.earned = min(s.earned, s.applicable)
        areas[area].add(s)
    total = Score()
    for s in areas.values():
        total.add(s)
    return {"areas": areas, "total": total, "rating": rating(total.percent),
            "answered_rating": rating(total.answered_percent)}


def visible_items(q: Questionnaire, answers: dict, group: str | None = None) -> list[Item]:
    return [i for i in q.items.values() if (group is None or i.group == group) and visible(q, i, answers)]


def path_choices(q: Questionnaire) -> list[tuple[str, list[Option]]]:
    """Project-setup choices: every group selector or question that some condition depends on."""
    refs = list(dict.fromkeys(
        c[0] for c in [*(i.condition for i in q.items.values()), *(g.selector_condition for g in q.groups.values())]
        if c))
    return [(r, q.choices(r)) for r in refs if q.choices(r)]


def main() -> None:
    """Parse report: items, options, conditions, and parsed max vs the header's points per group."""
    q = load()
    scored = [i for i in q.items.values() if i.scored]
    print(f"{len(q.groups)} groups, {len(q.items)} items, {len(scored)} scored, "
          f"{sum(1 for i in q.items.values() if i.manual_max is not None)} typed-in")
    unmatched = [(i.number, i.condition) for i in q.items.values()
                 if i.condition and match_option(i.condition[1], q.choices(i.condition[0])) is None]
    print(f"conditions: {sum(1 for i in q.items.values() if i.condition)}, unmatched: {len(unmatched)}")
    for u in unmatched[:10]:
        print("  unmatched", u)
    off = []
    for g in q.groups.values():
        parsed = max_for_group(q, g)
        if abs(parsed - g.points_available) > 0.5:
            off.append((g.number, g.points_available, parsed))
    print(f"groups whose parsed max differs from the header: {len(off)}")
    for o in off:
        print("  ", o)


def max_for_group(q: Questionnaire, g: Group) -> float:
    """Best-case applicable points of a group: the largest total over its path choices."""
    best = 0.0
    refs = [r for r, _ in path_choices(q) if r == g.number or (r in q.items and q.items[r].group == g.number)]
    combos = [{}]
    for r in refs:
        combos = [{**c, r: o.label} for c in combos for o in q.choices(r)] or combos
    for c in combos[:64]:
        total = sum(i.max_points for i in g.items if i.scored and visible(q, i, c))
        best = max(best, total)
    return best


if __name__ == "__main__":
    main()
