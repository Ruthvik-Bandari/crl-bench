"""Tiered quote matching: is a model's quote really in the letter, and where?

- tier 1: the quote is an exact substring; the span is exact.
- tier 2: equal after whitespace normalization; the span is mapped back to the original text.
- tier 2h: equal after whitespace normalization once whole "page furniture" lines (Reference ID,
  application number, "Page N", agency name and address, www.fda.gov, footnote URL lines with
  their wrapped continuation) are deleted from both the letter and the quote. The span is mapped
  back to the original text and may contain such lines in its middle.
- tier 3 (not verbatim), with flags saying what the model did:
  ``ellipsis`` (skipped text with "..." or the ellipsis character that the letter does not have
  there), ``header_stitch`` (a page header or footer sits in the quote, or had to be deleted from
  the letter), ``redaction_drop`` (a FOIA marker such as "(b) (4)" was dropped),
  ``escape_artifact`` (a literal backslash-n, a JSON escape leaked into the quote); and, when
  those repairs do not match but at least 95% of the quote's tokens occur in order within one
  window of the letter: ``ocr_repair`` (the model changed words, typically fixing OCR errors),
  ``elision`` (the model silently skipped letter text), ``punctuation`` (only punctuation
  differs).
- tier 0: no match.

"Verbatim" means tiers 1, 2 and 2h: one contiguous span of the letter, up to whitespace and page
furniture. Tier 3 is near-verbatim at best and is never counted as verbatim. A tier-3 match
carries the letter span it was located at (the window of its matched tokens) when one is found.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import product

from crl_bench.extract.redaction import MARKER_RE

HEADER_RE = re.compile(r"Reference\s+ID:?\s*\d+|Page\s+\d+(?:\s+of\s+\d+)?", re.IGNORECASE)
ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|…)\s*")
ESCAPES = ("\\n", "\\t", "\\r")
FURNITURE_LINES = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"Reference ID\s*:?\s*\d+.*",
        r"(?:NDA|BLA|ANDA) ?\d+(?: ?/ ?[A-Za-z-]+ ?\d*)?",  # "BLA 761427/Original 2"
        r"Page ?\d+(?: of \d+)?",
        r"U\.S\. Food and Drug Administration",
        r"Silver Spring, MD 20993",
        r"www\.fda\.gov",
    )
)
FOOTNOTE_LINE = re.compile(r"\d+\s+https?:/.*", re.IGNORECASE)
NEAR_COVERAGE = 0.95
NEAR_MIN_TOKENS = 5
NEAR_WINDOW_FACTOR = 4  # the window spans up to 2 quote lengths before and 3 after the anchor
_TOKEN = re.compile(r"\w+")

TIERS = ("1", "2", "2h", "3", "0")
FLAGS = (
    "ellipsis",
    "header_stitch",
    "redaction_drop",
    "escape_artifact",
    "ocr_repair",
    "elision",
    "punctuation",
)


@dataclass(frozen=True)
class QuoteMatch:
    tier: str  # one of TIERS
    start: int | None = None
    end: int | None = None
    flags: tuple[str, ...] = ()
    # Tier 3: the letter ranges of the matched pieces (skipped text between them is not in it);
    # empty means the whole [start, end) span.
    parts: tuple[tuple[int, int], ...] = ()

    @property
    def verbatim(self) -> bool:
        return self.tier in ("1", "2", "2h")


def furniture_ranges(text: str) -> list[tuple[int, int]]:
    """Character ranges of whole page-furniture lines (and wrapped footnote continuations)."""
    out: list[tuple[int, int]] = []
    pos = 0
    in_footnote = False
    for line in text.splitlines(keepends=True):
        body = line.strip()
        end = pos + len(line)
        if body and any(rx.fullmatch(body) for rx in FURNITURE_LINES):
            out.append((pos, end))
            in_footnote = False
        elif body and FOOTNOTE_LINE.fullmatch(body):
            out.append((pos, end))
            in_footnote = True
        elif in_footnote and body and len(body.split()) == 1:  # a wrapped URL fragment
            out.append((pos, end))
        else:
            in_footnote = False
        pos = end
    return out


def _prep(
    text: str,
    strip: tuple[re.Pattern[str], ...] = (),
    drop: list[tuple[int, int]] | None = None,
) -> tuple[str, list[int]]:
    """Drop ``strip`` matches and ``drop`` ranges, collapse whitespace; return text and map."""
    keep = [True] * len(text)
    for rx in strip:
        for m in rx.finditer(text):
            for i in range(m.start(), m.end()):
                keep[i] = False
    for a, b in drop or []:
        for i in range(a, b):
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
    joined = "".join(out).rstrip()
    return joined, idx[: len(joined)]


def _find_segments(
    segments: list[str], text: str, idx: list[int]
) -> tuple[int, int, tuple[tuple[int, int], ...]] | None:
    """All segments in order; the original span from the first start to the last end, and the
    original range of each segment."""
    pos = 0
    first: int | None = None
    last = 0
    parts: list[tuple[int, int]] = []
    for seg in segments:
        j = text.find(seg, pos)
        if j < 0:
            return None
        if first is None:
            first = idx[j]
        pos = j + len(seg)
        last = idx[pos - 1] + 1
        parts.append((idx[j], last))
    return None if first is None else (first, last, tuple(parts))


def _artifact_ellipses(quote: str, norm_text: str) -> list[re.Match[str]]:
    """Ellipses in the quote that the letter does not have at that place."""
    found = []
    for m in ELLIPSIS_RE.finditer(quote):
        before = _prep(quote[max(0, m.start() - 12) : m.start()])[0]
        after = _prep(quote[m.end() : m.end() + 12])[0]
        mark = m.group().strip()
        if f"{before}{mark}" in norm_text or f"{mark}{after}" in norm_text:
            continue  # the letter itself has this ellipsis here
        found.append(m)
    return found


def surface_flags(quote: str, norm_text: str = "") -> tuple[str, ...]:
    found = []
    if _artifact_ellipses(quote, norm_text):
        found.append("ellipsis")
    if HEADER_RE.search(quote):
        found.append("header_stitch")
    if any(e in quote for e in ESCAPES):
        found.append("escape_artifact")
    return tuple(found)


def _tokens(text: str) -> list[str]:
    return [t.casefold() for t in _TOKEN.findall(text)]


def _near_verbatim(
    quote: str, text: str
) -> tuple[tuple[str, ...], tuple[int, int], tuple[tuple[int, int], ...]] | None:
    """Flags and the original-text span when >= 95% of the quote's tokens occur in order within
    one letter window (page-furniture tokens are not part of the letter for this purpose)."""
    qt = _tokens(quote)
    if len(qt) < NEAR_MIN_TOKENS:
        return None
    furniture = furniture_ranges(text)
    toks: list[tuple[str, int, int]] = []
    for m in _TOKEN.finditer(text):
        if not any(a <= m.start() < b for a, b in furniture):
            toks.append((m.group().casefold(), m.start(), m.end()))
    tt = [t for t, _, _ in toks]
    anchor = SequenceMatcher(None, qt, tt, autojunk=False).find_longest_match(
        0, len(qt), 0, len(tt)
    )
    if anchor.size < 2:
        return None
    base = anchor.b - anchor.a  # where the quote would start if nothing were skipped
    lo = max(0, base - 2 * len(qt))
    window = tt[lo : base + (NEAR_WINDOW_FACTOR - 1) * len(qt)]
    blocks = [
        b for b in SequenceMatcher(None, qt, window, autojunk=False).get_matching_blocks() if b.size
    ]
    matched = sum(b.size for b in blocks)
    if matched / len(qt) < NEAR_COVERAGE:
        return None
    gap = (blocks[-1].b + blocks[-1].size - blocks[0].b) - matched  # letter tokens skipped inside
    flags = []
    if gap >= 3:
        flags.append("elision")
    if len(qt) - matched >= 1:
        flags.append("ocr_repair")
    if not flags:
        flags.append("punctuation")
    first = toks[lo + blocks[0].b]
    last = toks[lo + blocks[-1].b + blocks[-1].size - 1]
    parts = tuple((toks[lo + b.b][1], toks[lo + b.b + b.size - 1][2]) for b in blocks)
    return tuple(flags), (first[1], last[2]), parts


def match_quote(quote: str, text: str) -> QuoteMatch:
    if quote and (i := text.find(quote)) >= 0:
        return QuoteMatch("1", i, i + len(quote))
    norm_text, idx = _prep(text)
    norm_quote, _ = _prep(quote)
    if norm_quote and (j := norm_text.find(norm_quote)) >= 0:
        return QuoteMatch("2", idx[j], idx[j + len(norm_quote) - 1] + 1)
    f_text, f_idx = _prep(text, drop=furniture_ranges(text))
    f_quote, _ = _prep(quote, drop=furniture_ranges(quote))
    if f_quote and (j := f_text.find(f_quote)) >= 0:
        return QuoteMatch("2h", f_idx[j], f_idx[j + len(f_quote) - 1] + 1)

    q = quote
    flags: list[str] = []
    if any(e in q for e in ESCAPES) and not any(e in text for e in ESCAPES):
        flags.append("escape_artifact")
        for e in ESCAPES:
            q = q.replace(e, " ")
    segments = [q]
    artifacts = _artifact_ellipses(q, norm_text)
    if artifacts:
        flags.append("ellipsis")
        segments, pos = [], 0
        for m in artifacts:
            segments.append(q[pos : m.start()])
            pos = m.end()
        segments.append(q[pos:])
    quote_has_header = bool(HEADER_RE.search(q))
    # Try repairs from least to most invasive; the first that matches decides the flags.
    for headers, redactions in product((False, True), repeat=2):
        strip_text = tuple(rx for on, rx in ((headers, HEADER_RE), (redactions, MARKER_RE)) if on)
        t, tidx = _prep(text, strip_text)
        segs = [s for s in (_prep(s, strip_text)[0] for s in segments) if s]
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
        return QuoteMatch("3", span[0], span[1], tuple(sorted(set(out))), span[2])
    near = _near_verbatim(quote, text)
    if near is not None:
        near_flags, (a, b), parts = near
        return QuoteMatch(
            "3",
            a,
            b,
            tuple(sorted(set(surface_flags(quote, norm_text)) | set(near_flags))),
            parts,
        )
    return QuoteMatch("0", flags=surface_flags(quote, norm_text))


MAX_OCCURRENCES = 20


def _all_exact(hay: str, needle: str) -> list[int]:
    out: list[int] = []
    pos = hay.find(needle)
    while pos >= 0 and len(out) < MAX_OCCURRENCES:
        out.append(pos)
        pos = hay.find(needle, pos + max(1, len(needle)))
    return out


def match_quote_all(quote: str, text: str) -> list[QuoteMatch]:
    """Every place the quote occurs, in letter order (letters repeat boilerplate).

    Tiers 1, 2 and 2h: every non-overlapping occurrence at the first tier that matches. Tier 3: the
    first match, then the match repeated with each already-claimed span masked out of the letter,
    until none is left. No match: ``[QuoteMatch("0", ...)]``. The first element is always what
    ``match_quote`` returns.
    """
    if quote and text.find(quote) >= 0:
        return [QuoteMatch("1", i, i + len(quote)) for i in _all_exact(text, quote)]
    norm_text, idx = _prep(text)
    norm_quote, _ = _prep(quote)
    if norm_quote and norm_text.find(norm_quote) >= 0:
        return [
            QuoteMatch("2", idx[j], idx[j + len(norm_quote) - 1] + 1)
            for j in _all_exact(norm_text, norm_quote)
        ]
    f_text, f_idx = _prep(text, drop=furniture_ranges(text))
    f_quote, _ = _prep(quote, drop=furniture_ranges(quote))
    if f_quote and f_text.find(f_quote) >= 0:
        return [
            QuoteMatch("2h", f_idx[j], f_idx[j + len(f_quote) - 1] + 1)
            for j in _all_exact(f_text, f_quote)
        ]
    first = match_quote(quote, text)
    out = [first]
    masked = text
    while out[-1].tier == "3" and out[-1].start is not None and out[-1].end is not None:
        if len(out) >= MAX_OCCURRENCES:
            break
        a, b = out[-1].start, out[-1].end
        masked = masked[:a] + "\x00" * (b - a) + masked[b:]
        again = match_quote(quote, masked)
        if again.tier != "3" or again.start is None:
            break
        out.append(again)
    return out
