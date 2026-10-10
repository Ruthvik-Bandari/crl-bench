"""Detect FOIA exemption markers such as ``(b)(4)`` in letter or page text."""

from __future__ import annotations

import re

from crl_bench.schemas import CharSpan, RedactionSpan

# `b` plus its OCR variants (B D 6 h); whitespace allowed inside and between parentheses.
_MARKER = re.compile(
    r"\(\s*[bBD6h]\s*\)\s*\(\s*(?P<num>[1-9])\s*\)(?:\s*\(\s*(?P<sub>[A-F])\s*\))?"
)
# Token directly before a marker (at most one space between): ends in a digit or digit+letter.
_PRECEDING_TOKEN = re.compile(r"(\S+) ?$")
_STATUTE_TAIL = re.compile(r"\d[A-Za-z]?$")
_HEADER_LINE = re.compile(r"(?im)^\s*page\s+\d+\b.*$")
_FULLY_REDACTED_MAX_CHARS = 40


def _is_statute_reference(text: str, start: int) -> bool:
    if start == 0:
        return False
    if text[start - 1] == ")":
        return True
    token = _PRECEDING_TOKEN.search(text, 0, start)
    return token is not None and _STATUTE_TAIL.search(token.group(1)) is not None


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
