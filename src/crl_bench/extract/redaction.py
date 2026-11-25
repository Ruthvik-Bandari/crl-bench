"""Detect FOIA exemption markers such as ``(b)(4)`` in letter or page text.

Markers attached to a statute or section number (``505(b)(2)``, ``314.125 (b)(2)``) are not
redactions. A page footer glued to the marker run (``Reference ID: 5359825(b) (4)``) is not a
statute. Known miss: a redaction glued to a letter+digit, as in ``(R4(b) (4)``, is treated as a
statute reference.
"""

from __future__ import annotations

import re

from crl_bench.schemas import CharSpan, RedactionSpan

# `b` plus its OCR variants (B D 6 h); horizontal whitespace (any Unicode space except "\n",
# e.g. NBSP) allowed inside and between parentheses. A literal b/B may wrap onto the next line
# ("(b) \n(4)", a PDF stamp broken by layout); an OCR variant may not, and no marker spans a
# blank line, so a numbered list "(6)\n\n(7)" or
# "(6)\n(7)" is not read as b7.
# Only exemption 7 takes a subpart, and only on the same line, so "(b) (4)\n(A) Provide" never
# swallows the "(A)" that starts the next paragraph.
MARKER_RE = re.compile(
    r"\([^\S\n]*(?:[bB][^\S\n]*\)[^\S\n]*(?:\n[^\S\n]*)?|[D6h][^\S\n]*\)[^\S\n]*)\([^\S\n]*"
    r"(?:(?P<seven>7)[^\S\n]*\)(?:[^\S\n]*\([^\S\n]*(?P<sub>[A-F])[^\S\n]*\))?"
    r"|(?P<num>[1-9])[^\S\n]*\))"
)
_WINDOW = 40
_SUBPARTS = r"(?:\([A-Za-z0-9]{1,3}\))*\Z"
# PDF page footer, glued or spaced to the marker run that ends the page: never a statute.
_FOOTER = re.compile(r"Reference\s+ID:?\s*[\d\s]+\Z", re.IGNORECASE)
# Marker glued to a statute-shaped number: 505(b)(2), 314.50(d)(b)(1), 3A(b)(4). A dotted number
# or at most four digits; a longer digit run (a reference ID) is not a statute.
_GLUED_STATUTE = re.compile(r"(?:\d+\.\d+[A-Za-z]?|(?<!\d)\d{1,4}[A-Za-z]?)" + _SUBPARTS)
# Marker one space after a statute-shaped number: "314.125 (b)(2)", "section 505 (b)(2)".
_SPACED_STATUTE = re.compile(
    r"(?:\d+\.\d+[A-Za-z]?"
    r"|(?:section|sec\.?|\u00a7)\s*\d+[A-Za-z]?"
    r"|(?P<bare>(?<![\w.])\d{3}[A-Za-z]?))" + _SUBPARTS,
    re.IGNORECASE,
)
_AFTER_DIGIT_GROUP = re.compile(r"\d\s+\Z")
_HEADER_LINE = re.compile(r"(?im)^\s*page\s+\d+\b.*$")
_FULLY_REDACTED_MAX_CHARS = 40


def _is_statute_reference(text: str, start: int) -> bool:
    if start == 0:
        return False
    if _FOOTER.search(text[max(0, start - _WINDOW) : start]):
        return False
    if text[start - 1] == " ":
        window = text[max(0, start - 1 - _WINDOW) : start - 1]
        m = _SPACED_STATUTE.search(window)
        if m is None:
            return False
        # "46 971 (b) (4)": a bare 3-digit group after another digit group is an ID tail.
        return not (m["bare"] and _AFTER_DIGIT_GROUP.search(window[: m.start()]))
    window = text[max(0, start - _WINDOW) : start]
    return _GLUED_STATUTE.search(window) is not None


def find_redactions(text: str) -> list[RedactionSpan]:
    """Return FOIA exemption markers in ``text``, sorted and non-overlapping."""
    found: list[RedactionSpan] = []
    for m in MARKER_RE.finditer(text):
        if _is_statute_reference(text, m.start()):
            continue
        found.append(
            RedactionSpan(
                span=CharSpan(start=m.start(), end=m.end()),
                exemption=f"b{m['seven'] or m['num']}{m['sub'] or ''}",
                raw=m.group(0),
            )
        )
    return found


def is_fully_redacted(page_text: str) -> bool:
    """True when the page has a marker and next to nothing else beyond running headers."""
    redactions = find_redactions(page_text)
    if not redactions:
        return False
    pieces: list[str] = []
    pos = 0
    for r in redactions:
        pieces.append(page_text[pos : r.span.start])
        pos = r.span.end
    pieces.append(page_text[pos:])
    remainder = _HEADER_LINE.sub("", " ".join(pieces))
    return len("".join(remainder.split())) < _FULLY_REDACTED_MAX_CHARS
