"""Deterministic, section-aware chunking with source offsets.

A chunk is a contiguous slice ``doc_text[start:end]`` (the stored text is always that slice,
so ``sha256(doc_text[start:end]) == text_sha256`` holds by construction). Pipeline:

1. Running headers/footers (a line among the first or last three lines of a page that repeats
   on at least half the pages) are *furniture*: they stay in the text but are never part of a
   chunk, and no chunk spans one.
2. A table-of-contents region (a run of dot-leader or trailing-page-number heading lines) is
   the section ``toc`` and is not chunked.
3. Heading lines open sections (numbered, roman, lettered or all-caps). A heading with no
   body before the next heading is absorbed by it. Text before the first heading is ``front``.
4. Inside a section, whole paragraphs (blank-line separated) are packed greedily up to
   ``max_approx_tokens`` (``ceil(chars / 4)``). A longer paragraph is split at sentence
   boundaries, with a hard cut at whitespace as the last resort. There is no overlap.
5. A tail under ``min_approx_tokens`` takes whole units back from the previous chunk of its
   section while both stay within their limits (a plain merge could never fit the budget).

eCFR sections get one section per top-level paragraph ``(a)``, ``(b)``, ... (``p-a``), plus
``body`` for the heading and any lead-in. Section paths contain only numbers, letters and
ordinals, never heading text; a repeated path gets ``-2``, ``-3``, ... deterministically.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import ceil

from crl_bench.corpus.ids import cfr_paragraph_slug, section_slug
from crl_bench.corpus.text import DocText
from crl_bench.hashing import sha256_text
from crl_bench.schemas import Chunk, ChunkingSection, CorpusDoc, CorpusKind, SkipReason

CHUNKER_VERSION = "chunk-2"
INDEX_VIEW_VERSION = "index-2"  # R7: the document-context header in front of the index view
_GUIDANCE_TITLE_CHARS = 200
_CHARS_PER_TOKEN = 4
_EDGE_LINES = 3
_MAX_HEADING_CHARS = 120
_MAX_HEADING_WORDS = 20
_HEADING = re.compile(r"^(?P<num>[IVXLC]+|[A-Z]|\d+(?:\.\d+)*)(?P<dot>\.?)\s+(?P<rest>[A-Z].*)$")
_MARGIN_ANY = re.compile(r"^\d{1,4}(?:\s|$)")
_LEADING_NUMBER = re.compile(r"^\d{1,4}(?=\s|$)")
_MARGIN = re.compile(r"^\d{1,4}\s+(?P<rest>\S.*)$")
_MAX_LIST_WORDS = 12
_MIN_WORDS = 4
_MIN_TOKENS = 40
_MAX_FURNITURE_WORDS = 15
_MAX_TOC_WORDS = 12
_MARGIN_SHARE = 0.45  # a "line-numbered" document: this share of lines starts with a number
_PROSE_WORDS = frozenset(
    {"should", "shall", "must", "may", "will", "is", "are", "can", "could", "would"}
    | {"does", "do", "has", "have", "was", "were"}
)
_ROMAN_LONE = re.compile(r"^[ivxlc]+$")
_MIN_CAPS_LETTERS = 5
_TOC_LEADER = re.compile(r"\.{3,}|(?:\.\s){3,}")  # a heading never contains one
_DOT_LEADER = re.compile(r"\.{4,}|(?:\.\s){4,}|(?:\.\s?){2,}\d{1,3}$")  # a TOC line's leader
_TOC_PAGE = re.compile(r"\s\d{1,3}$")
_TOC_TITLE = re.compile(r"^(?:table\s+of\s+)?contents\s*:?$", re.IGNORECASE)
_SENTENCE = re.compile(r"[.!?][)\"\u201d\u2019]?(?=\s+[A-Z0-9(\u201c\"\u2018'])")
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
_TOP_LABEL = re.compile(r"\([^)]*\)")


class ChunkingError(ValueError):
    """The chunker produced an inconsistent result (for example a duplicate chunk id)."""


class ChunkWithText(Chunk):
    """A chunk with its text: the local (git-ignored) ``chunks.jsonl`` row."""

    text: str


def approx_tokens(chars: int) -> int:
    return ceil(chars / _CHARS_PER_TOKEN)


# ---- lines ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Line:
    start: int  # raw line span (no newline)
    end: int
    s: int  # stripped span; s == e for a blank line
    e: int


def _lines(text: str) -> list[_Line]:
    out: list[_Line] = []
    pos = 0
    for raw in text.split("\n"):
        end = pos + len(raw)
        body = raw.strip()
        if body:
            s = pos + (len(raw) - len(raw.lstrip()))
            out.append(_Line(pos, end, s, s + len(body)))
        else:
            out.append(_Line(pos, end, pos, pos))
        pos = end + 1
    return out


def _blank(line: _Line) -> bool:
    return line.s == line.e


def _furniture(text: str, doc: DocText, lines: list[_Line]) -> set[int]:
    """Indices of running header/footer lines (empty when there are fewer than two pages)."""
    pages = len(doc.page_spans)
    if pages < 2:
        return set()
    starts = [p.start for p in doc.page_spans]
    by_page: list[list[int]] = [[] for _ in range(pages)]
    for i, line in enumerate(lines):
        if (
            not _blank(line)
            and line.e - line.s <= _MAX_HEADING_CHARS
            and len(text[line.s : line.e].split()) <= _MAX_FURNITURE_WORDS
        ):
            by_page[max(0, bisect_right(starts, line.s) - 1)].append(i)

    def key(i: int) -> str:
        flat = re.sub(r"\d+", "#", " ".join(text[lines[i].s : lines[i].e].split())).lower()
        return "#" if _ROMAN_LONE.fullmatch(flat) else flat  # a lone roman page number

    edge: list[list[int]] = [sorted({*idx[:_EDGE_LINES], *idx[-_EDGE_LINES:]}) for idx in by_page]
    seen = Counter(k for idx in edge for k in {key(i) for i in idx})
    need = max(2, ceil(pages / 2))
    return {i for idx in edge for i in idx if seen[key(i)] >= need}


# ---- headings and the table of contents ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Head:
    kind: str  # alpha | int | dec | caps
    token: str


def _classify(line: str, *, margin: bool = False) -> _Head | None:
    """Heading kind and number of ``line``; a draft's margin line number is looked through."""
    if margin:
        m = _MARGIN.match(line)
        through = _classify_bare(m["rest"]) if m else None
        if through is not None:
            return through
    return _classify_bare(line)


def is_line_numbered(text: str) -> bool:
    """A draft whose every line carries a margin line number (consecutive 1-4 digit numbers).

    At least ``_MARGIN_SHARE`` of the lines start with a number and most of those continue the
    previous one by exactly one, which a table of data rows does not do.
    """
    return _line_numbered(text, _lines(text))


def _line_numbered(text: str, lines: list[_Line]) -> bool:
    live = [text[ln.s : ln.e] for ln in lines if not _blank(ln)]
    nums = [int(m.group(0)) for ln in live if (m := _LEADING_NUMBER.match(ln))]
    if len(live) < 10 or len(nums) < _MARGIN_SHARE * len(live) or len(nums) < 2:
        return False
    steps = sum(1 for a, b in pairwise(nums) if b == a + 1)
    return steps >= 0.6 * (len(nums) - 1)


def _classify_bare(line: str) -> _Head | None:
    if len(line) > _MAX_HEADING_CHARS or _TOC_LEADER.search(line):
        return None
    m = _HEADING.match(line)
    if m:
        num, dot, rest = m["num"], m["dot"], m["rest"]
        words = rest.split()
        prose = rest[-1] != "?" and any(w.lower().strip(",") in _PROSE_WORDS for w in words)
        if len(words) <= _MAX_HEADING_WORDS and rest[-1] not in ".;,:" and not prose:
            if "." in num:  # 2.1.4
                return _Head("dec", num)
            if num.isdigit():
                if (dot and len(words) <= _MAX_LIST_WORDS) or rest.isupper():
                    return _Head("int", num)
            elif dot:
                return _Head("alpha", num)
    letters = [c for c in line if c.isalpha()]
    if (
        3 <= len(line) <= 80
        and line[-1] not in ".;,"
        and line.upper() == line
        and len(letters) >= _MIN_CAPS_LETTERS
        and len(letters) * 10 >= len(line) * 6
    ):
        return _Head("caps", line)
    return None


def _wraps(text: str, lines: list[_Line], i: int) -> bool:
    """The line continues into a lowercase line: a list item, not a heading."""
    for ln in lines[i + 1 : i + 3]:
        if not _blank(ln):
            return text[ln.s].islower()
    return False


def _roman_value(token: str) -> int:
    total = 0
    for a, b in zip(token, [*token[1:], ""], strict=True):
        v = _ROMAN[a]
        total += -v if b and _ROMAN[b] > v else v
    return total


def _numbered(line: str) -> bool:
    """A heading number with a dot ("1.", "IV.", "2.1"); a bare "25 A_1 ..." table row is not."""
    m = _HEADING.match(line)
    return bool(m and (m["dot"] or "." in m["num"]))


def _heading_shaped(line: str) -> bool:
    return _numbered(line) or (line.upper() == line and any(c.isalpha() for c in line))


def _toc_like(line: str) -> bool:
    """A short, non-prose line with a dot leader, or a heading followed by a page number."""
    words = line.split()
    if not words or len(words) > _MAX_TOC_WORDS or words[0][0].islower():
        return False
    if _DOT_LEADER.search(line):
        return True
    return bool(_numbered(line) and _TOC_PAGE.search(line))


def _toc_regions(text: str, lines: list[_Line], furniture: set[int]) -> list[tuple[int, int]]:
    """Inclusive line ranges of table-of-contents regions.

    Three or more TOC-like lines, and the region is titled ("Contents") or most of its lines
    are heading-shaped TOC lines; ellipsis bullets and table rows never qualify.
    """
    live = [i for i, ln in enumerate(lines) if not _blank(ln) and i not in furniture]
    like = [i for i in live if _toc_like(text[lines[i].s : lines[i].e])]
    regions: list[tuple[int, int]] = []
    run: list[int] = []

    def close() -> None:
        if len(run) >= 3:
            first, last = run[0], run[-1]
            before = [i for i in live if i < first]
            titled = bool(before) and bool(
                _TOC_TITLE.match(text[lines[before[-1]].s : lines[before[-1]].e])
            )
            shaped = sum(_heading_shaped(text[lines[i].s : lines[i].e]) for i in run)
            span = sum(1 for i in live if first <= i <= last)
            if titled or shaped * 2 > span:
                regions.append((before[-1] if titled else first, last))
        run.clear()

    pos = {i: n for n, i in enumerate(live)}
    for i in like:
        if run and pos[i] - pos[run[-1]] > 3:  # more than two non-TOC lines in between
            close()
        run.append(i)
    close()
    return regions


@dataclass(slots=True)
class _Sec:
    path: str
    start: int
    end: int
    toc: bool = False
    cfr: str | None = None


class _Paths:
    """Section paths from heading numbers; no heading text ever enters a path."""

    def __init__(self) -> None:
        self.roman: str | None = None
        self.letter: str | None = None
        self.last_roman = 0
        self.last_int = 0
        self.caps = 0

    def accepts(self, head: _Head) -> bool:
        """A bare integer heading must continue its list (1, then 2, ...); lists restart at 1."""
        return head.kind != "int" or int(head.token) in (1, self.last_int + 1)

    def path(self, head: _Head) -> str:
        kind, token = head.kind, head.token
        if kind == "alpha":
            is_roman = set(token) <= set(_ROMAN)
            sequential = is_roman and _roman_value(token) == self.last_roman + 1
            kind = "roman" if sequential or (is_roman and len(token) > 1) else "letter"
        if kind == "roman":
            self.roman, self.letter, self.last_int = token, None, 0
            self.last_roman = _roman_value(token)
            return section_slug(token)
        if kind == "letter":
            self.letter, self.last_int = token, 0
            return section_slug(f"{self.roman}.{token}" if self.roman else token)
        if kind == "int":
            parts = [p for p in (self.roman, self.letter) if p]
            self.last_int = int(token)
            return section_slug(".".join([*parts, token]))
        if kind == "dec":
            self.roman = self.letter = None
            self.last_int = int(token.split(".")[0])
            return section_slug(token)
        self.caps += 1
        return f"sec-{self.caps}"


def _sections(text: str, lines: list[_Line], furniture: set[int]) -> list[_Sec]:
    margin = _line_numbered(text, lines)
    toc = _toc_regions(text, lines, furniture)
    in_toc = {i for a, b in toc for i in range(a, b + 1)}
    paths = _Paths()
    marks: list[tuple[int, str, bool]] = []  # (line index, path, is_toc)
    first_toc = {a: b for a, b in toc}
    i = 0
    while i < len(lines):
        if i in first_toc:
            marks.append((i, "toc", True))
            i = first_toc[i] + 1
            if i < len(lines):
                marks.append((i, "front", False))
            continue
        ln = lines[i]
        if not _blank(ln) and i not in furniture and i not in in_toc:
            head = _classify(text[ln.s : ln.e], margin=margin)
            if head is not None and head.kind != "caps" and _wraps(text, lines, i):
                head = None
            if head is not None and paths.accepts(head):
                marks.append((i, paths.path(head), False))
        i += 1
    marks = _absorb_bare_headings(lines, furniture, marks)
    first = next((k for k, ln in enumerate(lines) if not _blank(ln)), None)
    if first is not None and (not marks or first < marks[0][0]):
        marks.insert(0, (first, "front", False))
    out: list[_Sec] = []
    for n, (idx, path, is_toc) in enumerate(marks):
        end = lines[marks[n + 1][0]].start if n + 1 < len(marks) else len(text)
        out.append(_Sec(path, lines[idx].start, end, toc=is_toc))
    return out


def _absorb_bare_headings(
    lines: list[_Line], furniture: set[int], marks: list[tuple[int, str, bool]]
) -> list[tuple[int, str, bool]]:
    """A heading with no body before the next heading starts the next heading's section."""
    out: list[tuple[int, str, bool]] = []
    pending: int | None = None
    for n, (idx, path, is_toc) in enumerate(marks):
        start = idx if pending is None else pending
        nxt = marks[n + 1][0] if n + 1 < len(marks) else None
        bare = (
            not is_toc
            and path not in ("front",)
            and nxt is not None
            and not marks[n + 1][2]
            and all(_blank(lines[j]) or j in furniture for j in range(idx + 1, nxt))
        )
        if bare:
            pending = start
        else:
            out.append((start, path, is_toc))
            pending = None
    return out


# ---- paragraphs, packing, merging ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Unit:
    s: int
    e: int
    contig: bool  # no furniture line between this unit and the previous one


def _paragraph_spans(
    lines: list[_Line], lo: int, hi: int, furniture: set[int], *, per_line: bool
) -> list[_Unit]:
    out: list[_Unit] = []
    cur: tuple[int, int, bool] | None = None
    broken = False
    for i in range(lo, hi):
        ln = lines[i]
        if i in furniture:
            if cur:
                out.append(_Unit(cur[0], cur[1], cur[2]))
                cur = None
            broken = True
        elif _blank(ln):
            if cur:
                out.append(_Unit(cur[0], cur[1], cur[2]))
                cur = None
        elif cur and not per_line:
            cur = (cur[0], ln.e, cur[2])
        else:
            if cur:
                out.append(_Unit(cur[0], cur[1], cur[2]))
            cur = (ln.s, ln.e, not broken)
            broken = False
    if cur:
        out.append(_Unit(cur[0], cur[1], cur[2]))
    return out


def _cut(text: str, s: int, e: int, limit: int) -> list[tuple[int, int]]:
    """Hard cuts of ``text[s:e]`` into pieces of at most ``limit`` characters, at whitespace."""
    pieces: list[tuple[int, int]] = []
    while e - s > limit:
        window = text[s : s + limit + 1]
        k = window.rfind("\n")
        if k <= 0:
            k = max(window.rfind(" "), window.rfind("\t"))
        cut = s + k if k > 0 else s + limit
        stop = cut
        while stop > s and text[stop - 1].isspace():
            stop -= 1
        pieces.append((s, stop))
        s = cut
        while s < e and text[s].isspace():
            s += 1
    if s < e:
        pieces.append((s, e))
    return pieces


def _fit(text: str, unit: _Unit, limit: int) -> list[_Unit]:
    """``unit`` as is when it fits, else its sentences, else hard cuts."""
    if unit.e - unit.s <= limit:
        return [unit]
    bounds = [unit.s]
    for m in _SENTENCE.finditer(text, unit.s, unit.e):
        nxt = m.end()
        while nxt < unit.e and text[nxt].isspace():
            nxt += 1
        bounds.append(nxt)
    bounds.append(unit.e + 1)  # sentinel: the last sentence ends at unit.e
    out: list[_Unit] = []
    for a, b in pairwise(bounds):
        end = min(b, unit.e)
        while end > a and text[end - 1].isspace():
            end -= 1
        if end <= a:
            continue
        for ps, pe in _cut(text, a, end, limit):
            out.append(_Unit(ps, pe, unit.contig if not out else True))
    return out


def _pack(units: list[_Unit], limit: int) -> list[list[_Unit]]:
    """Greedy packing: whole units until the next one would pass ``limit`` or cross furniture."""
    groups: list[list[_Unit]] = []
    for u in units:
        if groups and u.contig and u.e - groups[-1][0].s <= limit:
            groups[-1].append(u)
        else:
            groups.append([u])
    return groups


def _rebalance(groups: list[list[_Unit]], min_chars: int, limit: int) -> list[list[_Unit]]:
    """Lift a tail under ``min_chars`` by moving whole units back from the previous chunk.

    Greedy packing leaves a short tail only because it did not fit the previous chunk, so a
    plain merge could never stay within ``limit``. Moving units keeps every chunk within the
    token budget (the passage budget of the RAG contexts); the move is skipped when it would
    cross furniture or leave the previous chunk itself below ``min_chars``.
    """
    for i in range(len(groups) - 1, 0, -1):
        prev, tail = groups[i - 1], groups[i]
        while (
            tail[-1].e - tail[0].s < min_chars
            and tail[0].contig
            and len(prev) >= 2
            and prev[-2].e - prev[0].s >= min_chars
            and tail[-1].e - prev[-1].s <= limit
        ):
            tail.insert(0, prev.pop())
    return groups


def _succ(cur: str, nxt: str) -> bool:
    """``nxt`` follows ``cur`` as a top-level paragraph token: b after a, aa after z, 2 after 1.

    One skipped letter is tolerated (a reserved paragraph) unless ``nxt`` could be a roman
    numeral, so (c) then (i) is nested while (h) then (i) is the next paragraph.
    """
    if cur.isdigit() and nxt.isdigit():
        return int(nxt) == int(cur) + 1
    if len(cur) == 1 and len(nxt) == 1 and cur.isalpha() and nxt.isalpha():
        gap = ord(nxt) - ord(cur)
        return gap == 1 or (gap == 2 and nxt.lower() not in "ivx")
    if cur.lower() == "z" and nxt.lower() in ("aa",):
        return True
    return (
        len(cur) == 2
        and len(nxt) == 2
        and cur[0] == cur[1]
        and nxt[0] == nxt[1]
        and ord(nxt[0]) - ord(cur[0]) == 1
    )


def _cfr_sections(doc: DocText) -> list[_Sec]:
    """One section per top-level paragraph; deeper labels and stray (i)/(1) nest in it.

    When the top letter jumps over one (h then j) and the skipped letter exists as a nested
    paragraph label before (j), such as (h)(1)(i), that paragraph is promoted to top level.
    """
    starts: list[tuple[str | None, int]] = [(None, 0)]
    current: str | None = None
    since: list[tuple[str, int]] = []  # (label, start) of paragraphs in the current group
    for label, span in doc.paragraph_spans:
        match = _TOP_LABEL.match(label)
        if match is None:
            since.append((label, span.start))
            continue
        token = match.group(0)[1:-1]
        if token != current and (current is None or _succ(current, token)):
            if current is not None and len(current) == 1 and len(token) == 1:
                skipped = chr(ord(current) + 1)
                if skipped != token:
                    hit = next(
                        (st for lab, st in reversed(since) if lab.endswith(f"({skipped})")), None
                    )
                    if hit is not None:
                        starts.append((f"({skipped})", hit))
            current = token
            starts.append((f"({token})", span.start))
            since = []
        else:
            since.append((label, span.start))
    out: list[_Sec] = []
    for n, (top, start) in enumerate(starts):
        end = starts[n + 1][1] if n + 1 < len(starts) else len(doc.text)
        path = "body" if top is None else cfr_paragraph_slug(top)
        out.append(_Sec(path, start, end, cfr=top))
    return out


# ---- the retrieval view and indexability --------------------------------------------------

_LIGATURES = {
    "\u019f": "ti",  # the broken "ti" glyph some PDFs emit (paƟents)
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}
_LIGATURE_TABLE = str.maketrans(_LIGATURES)
# a margin line number, optionally preceded by a page number ("124 1020 For ..."): both go
_MARGIN_STRIP = re.compile(r"^[ \t]*(?:\d{1,3}[ \t]+(?=\d{3,4}(?:[ \t]|$)))?\d{1,4}(?:[ \t]+|$)")
_CFR_HEADING = re.compile(r"^§\s*\S+\s*(?P<heading>.*)$")
_NUMERAL_TOKEN = re.compile(r"^(?:\d{1,4}|[ivxlcIVXLC]+|page|of)[.)]?$")


def cfr_heading(first_chunk_text: str) -> str:
    """The eCFR section name from the first line of a section's text (``§ 314.50 <heading>``)."""
    first = first_chunk_text.split("\n", 1)[0].strip()
    match = _CFR_HEADING.match(first)
    return match.group("heading").strip() if match else ""


def index_context(doc: CorpusDoc, cfr_paragraph: str | None, heading: str) -> str:
    """The document-context header of the index view (ruling R7), from manifest fields only.

    CFR: ``21 CFR <section>[<top paragraph>] <section heading>``; ICH: ``ICH <code>``;
    guidance: the title cut at 200 characters.
    """
    if doc.kind == "cfr":
        return " ".join(
            x for x in (f"21 CFR {doc.source_id}{cfr_paragraph or ''}", heading.strip()) if x
        )
    if doc.kind == "ich":
        return f"ICH {doc.source_id}"
    return doc.title[:_GUIDANCE_TITLE_CHARS].strip()


def index_text(text: str, *, line_numbered: bool = False, context: str = "") -> str:
    """The retrieval/index view of chunk text; the chunk's offsets and sha stay on the original.

    Maps broken ligature glyphs, applies NFKC (math italic, compatibility forms) and, only when
    the whole document is line-numbered, strips the leading margin number of every line (a
    line that is just a number becomes empty). Other documents never lose a digit. A non-empty
    ``context`` (see ``index_context``) is put on its own first line (``INDEX_VIEW_VERSION``).
    """
    text = unicodedata.normalize("NFKC", text.translate(_LIGATURE_TABLE))
    if line_numbered:
        text = "\n".join(_MARGIN_STRIP.sub("", ln) for ln in text.split("\n"))
    if context:
        text = f"{unicodedata.normalize('NFKC', context.translate(_LIGATURE_TABLE))}\n{text}"
    return text


def skip_reason(
    text: str, tokens: int, *, kind: CorpusKind = "fda_guidance", line_numbered: bool = False
) -> SkipReason | None:
    """Why a chunk is not worth ranking (``None`` when indexable); judged on ``index_text``.

    eCFR chunks are never ``too_short``: a short regulatory paragraph or a section title is
    still citable text.
    """
    view = index_text(text, line_numbered=line_numbered)
    words = view.split()
    if all(_NUMERAL_TOKEN.fullmatch(w) for w in words):
        return "numeral_only"
    if not re.search(r"[A-Za-z]{3,}", view):
        return "no_alpha_token"
    short = len(re.findall(r"[A-Za-z]+", view)) < _MIN_WORDS and tokens < _MIN_TOKENS
    return "too_short" if short and kind != "cfr" else None


def boilerplate_key(text: str, *, line_numbered: bool = False) -> str:
    """Normalized text used to find a passage repeated across document families."""
    flat = " ".join(index_text(text, line_numbered=line_numbered).split())
    return re.sub(r"\d+", "#", flat).lower()


@dataclass(frozen=True, slots=True)
class ChunkResult:
    chunks: list[tuple[Chunk, str]]
    toc_regions: int  # table-of-contents regions left out of the chunks
    toc_chars: int
    line_numbered: bool = False


def chunk_document(
    doc_id: str, doc: DocText, kind: CorpusKind, cfg: ChunkingSection
) -> list[tuple[Chunk, str]]:
    """Chunks of one document in text order, each with its text (``doc.text[start:end]``)."""
    return chunk_document_ex(doc_id, doc, kind, cfg).chunks


def chunk_document_ex(
    doc_id: str, doc: DocText, kind: CorpusKind, cfg: ChunkingSection
) -> ChunkResult:
    """``chunk_document`` plus what the table-of-contents rule dropped."""
    text = doc.text
    if not text.strip():
        return ChunkResult([], 0, 0, False)
    lines = _lines(text)
    limit = cfg.max_approx_tokens * _CHARS_PER_TOKEN
    min_chars = cfg.min_approx_tokens * _CHARS_PER_TOKEN
    cfr = kind == "cfr"
    furniture: set[int] = set() if cfr else _furniture(text, doc, lines)
    numbered = not cfr and _line_numbered(text, lines)
    sections = _cfr_sections(doc) if cfr else _sections(text, lines, furniture)
    line_starts = [ln.start for ln in lines]
    page_starts = [p.start for p in doc.page_spans]

    def page_of(offset: int) -> int:
        return max(0, bisect_right(page_starts, offset) - 1) + 1

    used: set[str] = set()
    paths_used: set[str] = set()
    out: list[tuple[Chunk, str]] = []
    toc_regions = toc_chars = 0
    for sec in sections:
        if sec.toc:
            toc_regions, toc_chars = toc_regions + 1, toc_chars + (sec.end - sec.start)
            continue
        lo = bisect_right(line_starts, sec.start) - 1
        hi = bisect_right(line_starts, sec.end - 1) if sec.end > sec.start else lo
        units = [
            piece
            for unit in _paragraph_spans(lines, lo, hi, furniture, per_line=cfr)
            for piece in _fit(text, unit, limit)
        ]
        spans = [(g[0].s, g[-1].e) for g in _rebalance(_pack(units, limit), min_chars, limit)]
        if not spans:
            continue
        path, n = sec.path, 2
        while path in paths_used:
            path, n = f"{sec.path}-{n}", n + 1
        paths_used.add(path)
        for index, (c_start, c_end) in enumerate(spans):
            chunk_text = text[c_start:c_end]
            chunk_id = f"{doc_id}#{path}#{index}"
            if chunk_id in used:
                raise ChunkingError(f"duplicate chunk id {chunk_id}")
            used.add(chunk_id)
            reason = skip_reason(
                chunk_text, approx_tokens(len(chunk_text)), kind=kind, line_numbered=numbered
            )
            first_page = page_of(c_start) if doc.page_spans else None
            last_page = page_of(c_end - 1) if doc.page_spans else None
            out.append(
                (
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        section_path=path,
                        chunk_index=index,
                        start=c_start,
                        end=c_end,
                        cfr_paragraph=sec.cfr,
                        approx_tokens=approx_tokens(len(chunk_text)),
                        text_sha256=sha256_text(chunk_text),
                        page_start=first_page,
                        page_end=last_page,
                        indexable=reason is None,
                        skip_reason=reason,
                    ),
                    chunk_text,
                )
            )
    if len({c.chunk_id for c, _ in out}) != len(out):
        raise ChunkingError(f"{doc_id}: duplicate chunk ids")
    return ChunkResult(out, toc_regions, toc_chars, numbered)
