"""Rule-based deficiency pre-segmenter: candidate spans for a human to accept, edit or delete.

Proposals are suggestions, never ground truth. They reach Label Studio only as *predictions*; code
never creates a gold label. A proposal starts at an item number (or, for an unnumbered discipline
section, at its first body line), excludes section headings, and ends before the next item,
heading or boilerplate closing, with trailing page furniture trimmed. Offsets index the canonical
letter text exactly: ``text[start:end]`` is the proposed quote.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from crl_bench.evaluation.quotes import furniture_ranges

# "1." / "(1)" / "1)" at the start of a line, followed by item text.
_NUM = re.compile(
    r"[ \t]*(?:(?P<dot>(?P<n1>\d{1,3})\.)|(?P<par>\((?P<n2>\d{1,3})\))|(?P<cp>(?P<n3>\d{1,3})\)))"
    r"(?=[ \t]+\S)"
)
_STYLES = ("dot", "cp", "par")
# "Page 2 - STN BL 125734/0 - Name" running headers and bare application-number lines.
_PAGE_HEADER = re.compile(
    r"(?:Page \d+\s*[\u2013\u2014-].*|(?:NDA|BLA|ANDA|STN)\s*\d+\s*(?:/\s*[A-Za-z0-9 -]+)?)",
    re.IGNORECASE,
)

# Discipline headings (case-insensitive, optional trailing colon).
DISCIPLINE_HEADINGS = frozenset(
    {
        "clinical",
        "clinical/statistical",
        "clinical pharmacology",
        "biopharmaceutics",
        "nonclinical",
        "non-clinical",
        "product quality",
        "manufacturing and product quality",
        "chemistry, manufacturing, and controls",
        "cmc",
        "drug substance",
        "drug product",
        "microbiology",
        "facility inspections",
        "facilities",
        "human factors",
        "devices",
        "statistical",
        "biostatistics",
        "bioresearch monitoring",
        "clinical microbiology",
        "safety",
        "efficacy",
    }
)
# Headings that end an item but are boilerplate sections, not deficiency sections.
BOILERPLATE_HEADINGS = frozenset(
    {
        "complete response",
        "other",
        "additional comments",
        "safety update",
        "prescribing information",
        "proprietary name",
        "carton and container labeling",
        "medication guide",
        "labeling",
        "risk evaluation and mitigation strategy requirements",
    }
)
# Sections of standard language: items and paragraphs under them are not proposed.
EXCLUDED_SECTIONS = frozenset({"complete response", "safety update"})
# E9: items FDA labels as comments or non-approvability issues are not deficiencies.
_NON_DEFICIENCY_HEADING = re.compile(
    r"additional comments?|not approvability|non-approvability|not deficienc|"
    r"comments? \(not|for your information",
    re.IGNORECASE,
)
_CLOSING = re.compile(
    r"(?:Within (?:one|1) year|You may (?:also )?request (?:an extension|a meeting)|"
    r"A resubmission must|If you have any questions|Sincerely|"
    r"Please submit your meeting request|The (?:drug )?product may not be legally marketed|"
    r"This is a representation of an electronic record)",
    re.IGNORECASE,
)
# An item that is only labeling-reservation boilerplate is not proposed.
_RESERVATION = re.compile(r"(?:\(?\d+[.)]\s*)?We reserve comment", re.IGNORECASE)
_MIN_SECTION_CHARS = 40
_FIRST_MAX = 3  # the first item of a letter (or of a restart) is numbered at most 3
_MAX_GAP = 10  # items are missing when redaction or OCR loses a number; a bigger jump is no item

Kind = Literal["numbered", "heading"]


@dataclass(frozen=True)
class Proposal:
    start: int
    end: int
    kind: Kind
    number: int | None = None  # the item number, for numbered proposals
    heading: str | None = None  # nearest discipline heading above, if any


@dataclass(frozen=True)
class _Line:
    start: int  # offset of the first character
    content_start: int  # first non-blank character
    content_end: int  # end of the stripped content
    end: int  # offset after the line break
    kind: str  # furn | num | head | disc | close | text | blank
    number: int | None = None
    style: str | None = None
    heading: str | None = None


def furniture_spans(text: str) -> list[tuple[int, int]]:
    """Ranges of page furniture lines: Reference ID, Page N, agency address, "Page N - STN ..."."""
    spans = list(furniture_ranges(text))
    pos = 0
    for line in text.splitlines(keepends=True):
        if _PAGE_HEADER.fullmatch(line.strip()):
            spans.append((pos, pos + len(line)))
        pos += len(line)
    return sorted(set(spans))


def furniture_edge(
    text: str, start: int, end: int, furniture: list[tuple[int, int]]
) -> tuple[str, int] | None:
    """``("starts" | "ends", offset)`` when the span's first or last non-space character lies on a
    page furniture line, else None."""
    body = text[start:end]
    first = start + (len(body) - len(body.lstrip()))
    last = end - 1 - (len(body) - len(body.rstrip()))
    for pos, edge in ((first, "starts"), (last, "ends")):
        if any(a <= pos < b for a, b in furniture):
            return edge, pos
    return None


def _is_heading(body: str) -> str | None:
    """The heading text when ``body`` is a heading line; ``disc:`` prefix marks a discipline."""
    key = body.rstrip(":").strip().lower()
    parts = [p.strip() for p in key.split("/")]
    if key in DISCIPLINE_HEADINGS or all(p in DISCIPLINE_HEADINGS for p in parts):
        return "disc:" + body.rstrip(":").strip()
    if key in BOILERPLATE_HEADINGS:
        return "head:" + body.rstrip(":").strip()
    letters = [c for c in body if c.isalpha()]
    if (
        len(body) <= 80
        and letters
        and not any(c.islower() for c in letters)
        and not body.endswith(".")
        and (len(letters) >= 6 or len(body.split()) >= 2)
    ):
        return "head:" + body
    words = body.rstrip(":").split()
    if (
        len(body) <= 60
        and 1 <= len(words) <= 6
        and not body.endswith((".", ",", ";", "?"))
        and all(w.replace("-", "").isalpha() for w in words)
        and all(w[0].isupper() or len(w) <= 3 for w in words)
        and words[0][0].isupper()
    ):
        return "sub:" + body
    return None


def _classify(text: str) -> list[_Line]:
    furn = furniture_spans(text)
    furn_starts = {a for a, _ in furn}
    lines: list[_Line] = []
    pos = 0
    for raw in text.splitlines(keepends=True):
        end = pos + len(raw)
        body = raw.strip()
        cs = pos + (len(raw) - len(raw.lstrip()))
        ce = cs + len(body)
        if not body:
            lines.append(_Line(pos, pos, pos, end, "blank"))
        elif pos in furn_starts:
            lines.append(_Line(pos, cs, ce, end, "furn"))
        elif m := _NUM.match(raw):
            style = next(s for s in _STYLES if m.group(s))
            n = int(m.group({"dot": "n1", "par": "n2", "cp": "n3"}[style]))
            lines.append(_Line(pos, pos + m.start(style), ce, end, "num", n, style))
        elif _CLOSING.match(body):
            lines.append(_Line(pos, cs, ce, end, "close"))
        elif (h := _is_heading(body)) is not None:
            kind, _, title = h.partition(":")
            lines.append(_Line(pos, cs, ce, end, kind, heading=title))
        else:
            lines.append(_Line(pos, cs, ce, end, "text"))
        pos = end
    return _demote_embedded(lines)


def _demote_embedded(lines: list[_Line]) -> list[_Line]:
    """A discipline or sub-heading must stand alone: a blank, furniture or heading line before
    it, or a blank line after it. Otherwise it is a wrapped fragment of ordinary text. A heading
    followed by a numbered item is never demoted, whatever precedes it."""
    out = list(lines)
    for i, ln in enumerate(lines):
        if ln.kind not in ("disc", "sub"):
            continue
        before = lines[i - 1].kind if i else "blank"
        after = lines[i + 1].kind if i + 1 < len(lines) else "blank"
        nxt = next(
            (x.kind for x in lines[i + 1 :] if x.kind not in ("blank", "disc", "sub")), "blank"
        )
        if nxt == "num":
            continue
        if before not in ("blank", "furn", "head", "disc", "sub", "close") and after != "blank":
            out[i] = _Line(ln.start, ln.content_start, ln.content_end, ln.end, "text")
    return out


_SALUTATION = re.compile(r"Dear\b", re.IGNORECASE)


def _excluded_flags(lines: list[_Line], text: str) -> list[bool]:
    """Per line: True inside a standard-language section (``EXCLUDED_SECTIONS``).

    A "COMPLETE RESPONSE" heading before the salutation is the letterhead title, not a section of
    standard language: it closes at the first numbered item or discipline heading, so a letter whose
    first deficiency has no discipline heading is still proposed.
    """
    flags: list[bool] = []
    inside = False
    letterhead = False  # inside the excluded section opened by a title before "Dear"
    salutation_seen = False
    has_salutation = any(_SALUTATION.match(text[x.content_start : x.content_end]) for x in lines)
    for ln in lines:
        if _SALUTATION.match(text[ln.content_start : ln.content_end]):
            salutation_seen = True
        if ln.kind in ("head", "disc"):
            h = (ln.heading or "").lower()
            inside = h in EXCLUDED_SECTIONS or bool(_NON_DEFICIENCY_HEADING.search(h))
            letterhead = (
                inside and h == "complete response" and has_salutation and not salutation_seen
            )
        elif ln.kind == "close" or (ln.kind == "num" and letterhead):
            inside = letterhead = False
        flags.append(inside)
    return flags


def _accepted_items(lines: list[_Line], skip: list[bool]) -> set[int]:
    """Indexes of numbered lines forming the letter's item chain (1, 2, 3, ...).

    Numbers keep increasing by at most ``_MAX_GAP`` and may restart after a heading. Only the
    dominant numbering style is used, so "(1)" sub-items of a "1." letter are not proposed.
    """
    best: set[int] = set()
    for style in _STYLES:
        chain: set[int] = set()
        last = 0
        heading_seen = False
        for i, ln in enumerate(lines):
            if ln.kind in ("head", "disc"):
                heading_seen = True
            elif ln.kind == "num" and ln.style == style and not skip[i]:
                n = ln.number or 0
                limit = _FIRST_MAX if last == 0 else last + _MAX_GAP
                if last < n <= limit or (n <= _FIRST_MAX and heading_seen and last > 0):
                    chain.add(i)
                    last = n
                    heading_seen = False
        if len(chain) > len(best):
            best = chain
    return best


def _trim_end(lines: list[_Line], first: int, boundary: int) -> int:
    """End offset of the item at lines[first:boundary], minus trailing blanks and furniture."""
    last = boundary - 1
    while last > first and lines[last].kind in ("blank", "furn"):
        last -= 1
    return lines[last].content_end


def presegment(text: str, *, headings: bool = False) -> list[Proposal]:
    """Candidate deficiency spans for ``text``, in letter order, never overlapping.

    Numbered items are always proposed. Unnumbered discipline sections are proposed only with
    ``headings=True`` (they are coarse and often hold several findings).
    """
    lines = _classify(text)
    skip = _excluded_flags(lines, text)
    items = _accepted_items(lines, skip)
    stops = {i for i, ln in enumerate(lines) if ln.kind in ("head", "disc", "sub", "close")} | items
    out: list[Proposal] = []
    heading: str | None = None
    for i, ln in enumerate(lines):
        if ln.kind == "disc":
            heading = ln.heading
        elif ln.kind in ("head", "close"):
            heading = None if ln.kind == "head" else heading
        boundary = next((j for j in range(i + 1, len(lines)) if j in stops), len(lines))
        if i in items:
            end = _trim_end(lines, i, boundary)
            if _RESERVATION.match(text[ln.content_start : ln.content_end]):
                continue
            out.append(Proposal(ln.content_start, end, "numbered", ln.number, heading))
        elif (
            headings
            and ln.kind == "disc"
            and not skip[i]
            and not any(i < j < boundary for j in items)
        ):
            first = next(
                (j for j in range(i + 1, boundary) if lines[j].kind == "text"),
                None,
            )
            if first is None:
                continue
            end = _trim_end(lines, first, boundary)
            start = lines[first].content_start
            if end - start >= _MIN_SECTION_CHARS and not _RESERVATION.match(text[start:end]):
                out.append(Proposal(start, end, "heading", None, ln.heading))
    return out
