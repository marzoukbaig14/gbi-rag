"""Repair text garbled by overlapping PDF text layers (ADR 0005). Code rules only, never an LLM.

The manual's headings were extracted twice, offset, so "Performance" reads "P Performance erformance":
fragments a and c around the full token b, with a + c == b. Rules, in order:

1. doubled punctuation: ",," -> ",", and ".." between digits -> "."
2. doubled leading capital: "LLevel" -> "Level"
3. full triple: "a b c" with a + c == b -> "b" (whitespace may include newlines)
4. triple missing one punctuation mark: a + x + c == b, x one non-alphanumeric char -> "b"
5. pairs with an echo no real text has: "MANA MANAGEMENT" (caps prefix >= 4), "Location ocation",
   "Inde Indexx", "Guy Guy," (see _pair)

Run `uv run python -m gbi_rag.textfix` to report fixes and remaining suspicious patterns.
"""

import re
import sys
from collections import Counter

TOKEN_RE = re.compile(r"\S+")
DOUBLE_COMMA_RE = re.compile(r",,")
DOUBLE_DOT_RE = re.compile(r"(?<=\d)\.\.(?=\d)")
DOUBLE_CAP_ECHO_RE = re.compile(r"(?<![A-Za-z])([A-Z])\1([A-Za-z]{2,})(\s+)\2(?![\w])")
DOUBLE_CAP_RE = re.compile(r"(?<![A-Za-z])([A-Z])\1(?=[a-z])")
# Triples whose fragments are both ordinary words are left alone ("in inside side").
COMMON_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "he", "her", "here", "his", "if", "in",
    "is", "it", "its", "me", "my", "no", "not", "of", "on", "one", "or", "our", "out", "over", "side", "so",
    "some", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to", "up", "us", "was",
    "we", "were", "what", "when", "where", "who", "with", "you", "day", "time", "way", "work", "how", "can",
    "all", "any", "may", "new", "now", "own", "set", "use", "less", "more", "with", "without", "under",
}


def _triple(a: str, b: str, c: str) -> str | None:
    """The repaired token if a, b, c are overlap fragments of b, else None.

    c may carry trailing punctuation that b lacks ("1-2010," after "90.1-2010"); it is kept.
    """
    c_core = c.rstrip(",.;:)")
    tail = c[len(c_core):]
    b_core = b.rstrip(",.;:)")
    if b.endswith(tail):
        tail = ""
    if not (a and c_core) or len(b_core) <= max(len(a), len(c_core)):
        return None
    if a.lower() in COMMON_WORDS and c_core.lower() in COMMON_WORDS:
        return None
    if a + c_core in (b, b_core):
        return b + tail
    # one punctuation mark lost between the fragments: "90" + "." + "1-2010"
    if (len(a) + len(c_core) + 1 == len(b) and b.startswith(a) and b.endswith(c_core)
            and not b[len(a)].isalnum()):
        return b + tail
    return None


def _pair(a: str, b: str) -> str | None:
    """The repaired text for two adjacent tokens, or None. Each rule needs an echo no real text has."""
    # "MANA MANAGEMENT": all-caps prefix of 4+ letters, then the full word. Known limit: a real heading
    # like "BASE BASEMENT" would lose its first word; none occur in the corpus (textfix report).
    if len(a) >= 4 and a.isalpha() and a.isupper() and b.isalpha() and b.isupper() and b.startswith(a) \
            and len(b) > len(a):
        return b
    # "Location ocation", "Level evel": capitalized word, then itself minus its first letter (5+ letters)
    if len(b) >= 5 and a[:1].isupper() and a[1:] == b and b.lower() not in COMMON_WORDS:
        return a
    # "Inde Indexx": prefix, then the word with its last letter doubled
    if len(a) >= 3 and a.isalpha() and len(b) == len(a) + 2 and b.startswith(a) and b[-1] == b[-2] \
            and b[-1].isalpha():
        return b[:-1]
    # "Guy Guy,", "Program Program’’s": capitalized word, then itself plus punctuation (doubled marks collapsed)
    if len(a) >= 3 and a.isalpha() and a[:1].isupper() and len(b) > len(a) and b.startswith(a) \
            and not b[len(a)].isalnum():
        return a + re.sub(r"([^\w\s])\1", r"\1", b[len(a):])
    return None


def fix_garbled(text: str) -> tuple[str, list[str]]:
    """Return (repaired text, list of fixes as 'before -> after' strings)."""
    fixes = []

    def note(pattern, repl, kind):
        nonlocal text

        def sub(m):
            fixes.append(f"{kind}: {m.group(0)!r}")
            return repl(m) if callable(repl) else repl

        text = pattern.sub(sub, text)

    note(DOUBLE_COMMA_RE, ",", "comma")
    note(DOUBLE_DOT_RE, ".", "dot")
    note(DOUBLE_CAP_ECHO_RE, lambda m: m.group(1) + m.group(2), "capital")
    note(DOUBLE_CAP_RE, lambda m: m.group(1), "capital")

    tokens = list(TOKEN_RE.finditer(text))
    out, last, i = [], 0, 0
    while i < len(tokens):
        a = tokens[i]
        fixed = _triple(a.group(0), tokens[i + 1].group(0), tokens[i + 2].group(0)) if i + 2 < len(tokens) else None
        if fixed:
            b, c = tokens[i + 1], tokens[i + 2]
            out += [text[last:a.start()], fixed]
            fixes.append(f"triple: {a.group(0)} {b.group(0)} {c.group(0)} -> {fixed}")
            last, i = c.end(), i + 3
            continue
        fixed = _pair(a.group(0), tokens[i + 1].group(0)) if i + 1 < len(tokens) else None
        if fixed:
            b = tokens[i + 1]
            out += [text[last:a.start()], fixed]
            fixes.append(f"pair: {a.group(0)} {b.group(0)} -> {fixed}")
            last, i = b.end(), i + 2
            continue
        i += 1
    out.append(text[last:])
    return "".join(out), fixes


def clean(text: str) -> str:
    return fix_garbled(text)[0]


def suspicious(text: str) -> list[str]:
    """Patterns left after fixing that look like layer overlap but no rule handles safely."""
    found = []
    tokens = TOKEN_RE.findall(text)
    for a, b in zip(tokens, tokens[1:]):
        al, bl = a.lower().strip(",.;:()"), b.lower().strip(",.;:()")
        if len(al) >= 2 and len(bl) > len(al) and bl.startswith(al) and al not in COMMON_WORDS and al.isalpha():
            found.append(f"{a} {b}")
        elif len(bl) >= 3 and len(al) > len(bl) and al.endswith(bl) and bl not in COMMON_WORDS and bl.isalpha():
            found.append(f"{a} {b}")
    found += [m.group(0) for m in re.finditer(r"\b\w*([a-z])\1\1\w*\b", text) if "www" not in m.group(0)]
    found += [m.group(0) for m in re.finditer(r"\S*(?:\.\.|’ss\b)\S*", text)]
    return found


def main() -> int:
    from gbi_rag.ingest import load_corpus

    applied, kinds, remaining = [], Counter(), Counter()
    for doc in load_corpus(clean_text=False):
        fixed, fixes = fix_garbled(doc["body"])
        applied += fixes
        kinds.update(f.split(":", 1)[0] for f in fixes)
        remaining.update(suspicious(fixed))
    print(f"Fixes applied: {len(applied)} ({', '.join(f'{k} {n}' for k, n in kinds.most_common())})")
    for f in list(dict.fromkeys(applied))[:: max(1, len(set(applied)) // 5)][:5]:
        print("  ", f)
    print(f"Suspicious patterns remaining: {sum(remaining.values())} ({len(remaining)} distinct)")
    for s, n in remaining.most_common(5):
        print(f"   {s!r} x{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
