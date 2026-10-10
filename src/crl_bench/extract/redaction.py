"""Detect FOIA exemption markers such as ``(b)(4)`` in letter or page text.

Markers attached to a statute or section number (``505(b)(2)``, ``314.125 (b)(2)``) are not
redactions. Known miss (about 1 in 915 on real data): a redaction glued to a letter+digit,
as in ``(R4(b) (4)``, is treated as a statute reference.
"""

from __future__ import annotations

import re

from crl_bench.schemas import CharSpan, RedactionSpan

# `b` plus its OCR variants (B D 6 h); whitespace allowed inside and between parentheses.
_MARKER = re.compile(
    r"\(\s*[bBD6h]\s*\)\s*\(\s*(?P<num>[1-9])\s*\)(?:\s*\(\s*(?P<sub>[A-F])\s*\))?"
)
_WINDOW = 40
_SUBPARTS = r"(?:\([A-Za-z0-9]{1,3}\))*\Z"
# Marker glued to a number (optionally with subparts): 505(b)(2), 314.50(d)(b)(1).
_GLUED_STATUTE = re.compile(r"\d[A-Za-z]?" + _SUBPARTS)
# Marker one space after a statute-shaped number: "314.125 (b)(2)", "section 505 (b)(2)".
_SPACED_STATUTE = re.compile(
    r"(?:\d+\.\d+[A-Za-z]?"
    r"|(?:section|sec\.?|\u00a7)\s*\d+[A-Za-z]?"
    r"|(?<![\w.])\d{3}[A-Za-z]?)" + _SUBPARTS,
    re.IGNORECASE,
)
_HEADER_LINE = re.compile(r"(?im)^\s*page\s+\d+\b.*$")
_FULLY_REDACTED_MAX_CHARS = 40


def _is_statute_reference(text: str, start: int) -> bool:
    if start == 0:
        return False
    if text[start - 1] == " ":
        window = text[max(0, start - 1 - _WINDOW) : start - 1]
        return _SPACED_STATUTE.search(window) is not None
    window = text[max(0, start - _WINDOW) : start]
    return _GLUED_STATUTE.search(window) is not None


def find_redactions(text: str) -> list[RedactionSpan]:
    """Return FOIA exemption markers in ``text``, sorted and non-overlapping."""
    found: list[RedactionSpan] = []
    for m in _MARKER.finditer(text):
        if _is_statute_reference(text, m.start()):
            continue
        found.append(
            RedactionSpan(
                span=CharSpan(start=m.start(), end=m.end()),
                exemption=f"b{m.group('num')}{m.group('sub') or ''}",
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
