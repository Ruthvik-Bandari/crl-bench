"""Three-tier quote matching: is a model's quote really in the letter, and where?

- tier 1: the quote is an exact substring; the span is exact.
- tier 2: equal after whitespace normalization; the span is mapped back to the original text.
- tier 3 (fuzzy): equal only after repairing a known model artifact, with flags saying which:
  ``ellipsis`` (the model skipped text with "..." or the ellipsis character), ``header_stitch``
  (a page header or footer such as "Reference ID: 123" or "Page 3 of 7" sits in the letter text
  or in the quote), ``redaction_drop`` (a FOIA marker such as "(b) (4)" was dropped), and
  ``escape_artifact`` (a literal backslash-n, a JSON escape leaked into the quote).
- tier 0: no match.

"Verbatim" means tiers 1 and 2: the quote is one contiguous span of the letter, up to whitespace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

from crl_bench.extract.redaction import MARKER_RE

HEADER_RE = re.compile(r"Reference\s+ID:?\s*\d+|Page\s+\d+(?:\s+of\s+\d+)?", re.IGNORECASE)
ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|…)\s*")
ESCAPES = ("\\n", "\\t", "\\r")

FLAGS = ("ellipsis", "header_stitch", "redaction_drop", "escape_artifact")


@dataclass(frozen=True)
class QuoteMatch:
    tier: int  # 0 none, 1 exact, 2 whitespace-normalized, 3 fuzzy
    start: int | None = None
    end: int | None = None
    flags: tuple[str, ...] = ()

    @property
    def verbatim(self) -> bool:
        return self.tier in (1, 2)


def _prep(text: str, strip: tuple[re.Pattern[str], ...] = ()) -> tuple[str, list[int]]:
    """Drop ``strip`` matches, collapse whitespace runs; return the text and an index map."""
    keep = [True] * len(text)
    for rx in strip:
        for m in rx.finditer(text):
            for i in range(m.start(), m.end()):
                keep[i] = False
    out: list[str] = []
    idx: list[int] = []
    prev_space = True
    for i, ch in enumerate(text):
        if not keep[i]:
            continue
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            idx.append(i)
            prev_space = True
        else:
            out.append(ch)
            idx.append(i)
            prev_space = False
    return "".join(out).rstrip(), idx[: len("".join(out).rstrip())]


def _find_segments(segments: list[str], text: str, idx: list[int]) -> tuple[int, int] | None:
    """All segments in order; the original span from the first start to the last end."""
    pos = 0
    first: int | None = None
    last = 0
    for seg in segments:
        j = text.find(seg, pos)
        if j < 0:
            return None
        if first is None:
            first = idx[j]
        pos = j + len(seg)
        last = idx[pos - 1] + 1
    return None if first is None else (first, last)


def surface_flags(quote: str) -> tuple[str, ...]:
    found = []
    if ELLIPSIS_RE.search(quote):
        found.append("ellipsis")
    if HEADER_RE.search(quote):
        found.append("header_stitch")
    if any(e in quote for e in ESCAPES):
        found.append("escape_artifact")
    return tuple(found)


def match_quote(quote: str, text: str) -> QuoteMatch:
    if quote and (i := text.find(quote)) >= 0:
        return QuoteMatch(1, i, i + len(quote))
    norm_text, idx = _prep(text)
    norm_quote, _ = _prep(quote)
    if norm_quote and (j := norm_text.find(norm_quote)) >= 0:
        return QuoteMatch(2, idx[j], idx[j + len(norm_quote) - 1] + 1)

    q = quote
    flags: list[str] = []
    if any(e in q for e in ESCAPES) and not any(e in text for e in ESCAPES):
        flags.append("escape_artifact")
        for e in ESCAPES:
            q = q.replace(e, " ")
    segments = [q]
    if ELLIPSIS_RE.search(q):
        flags.append("ellipsis")
        segments = ELLIPSIS_RE.split(q)
    quote_has_header = bool(HEADER_RE.search(q))
    # Try repairs from least to most invasive; the first that matches decides the flags.
    for headers, redactions in product((False, True), repeat=2):
        strip_text = tuple(rx for on, rx in ((headers, HEADER_RE), (redactions, MARKER_RE)) if on)
        t, tidx = _prep(text, strip_text)
        segs = [_prep(s, strip_text)[0] for s in segments]
        segs = [s for s in segs if s]
        span = _find_segments(segs, t, tidx) if segs else None
        if span is None:
            continue
        if not flags and not headers and not redactions:
            continue  # nothing was repaired: this is tier 2, already handled
        out = list(flags)
        if headers or quote_has_header:
            out.append("header_stitch")
        if redactions:
            out.append("redaction_drop")
        return QuoteMatch(3, span[0], span[1], tuple(sorted(set(out))))
    return QuoteMatch(0, flags=surface_flags(quote))
