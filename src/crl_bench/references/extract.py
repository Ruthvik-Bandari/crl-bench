"""Find regulatory citations in canonical letter text.

Every returned ``RawReference`` satisfies ``text[span.start:span.end] == raw`` (``raw`` is
capped at 120 characters, so a longer guidance title is clipped, never padded). Overlapping
matches are resolved in favour of the earliest, then longest, one.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from crl_bench.schemas import CharSpan, RawReference

_MAX = 120
_PARA = r"(?:\(\s?[A-Za-z0-9]{1,4}\s?\))*"
# The title number is captured so "40 CFR 211.5" is never mistaken for title 21.
_CFR_PREFIX = r"(?<!\d)\d{1,2}\s*C\.?\s*F\.?\s*R\.?"
_NUM = r"\d{1,4}(?!\d|\.\d)"
_NOT_CFR = r"(?!\s*C\.?\s*F\.?\s*R)"  # "21 CFR 25, 21 CFR 1271": "21" is a title, not a part
# A bare continuation joins to the previous CFR citation: "210.3 and 211.22", "parts 210 or 211".
_CONT_SEP = r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|through)\s+)"
# A number followed by a unit or quantity ("600.9 mL", "12 months") is a quantity, not a citation.
_NOT_QTY = (
    r"(?!\s?(?:%|\u00b0\s?[CF]|(?:mg|mcg|\u00b5g|ug|ng|pg|g|kg|ml|\u00b5l|ul|l|dl|mol|mmol|\u00b5mol|"
    r"nmol|mm|cm|nm|\u00b5m|m|ppm|ppb|ppt|iu|miu|cfu|da|kda|psi|rpm|hz|mhz|kv|v|w|min|mins|minutes?|"
    r"hours?|hrs?|h|s|sec|seconds?|percent|months?|weeks?|days?|years?|lots?|batches|"
    r"copies|units?|patients?|subjects?|sites?)(?![A-Za-z0-9])))"
)
_NOT_YEAR = r"(?!(?:19|20)\d\d(?!\d))"
_CONT_SECTION = re.compile(
    rf"{_CONT_SEP}(?:§§?\s*)?(\d{{2,4}}\.\d+(?!\d)(?:[A-Za-z](?![A-Za-z]))?{_PARA})"
    rf"{_NOT_CFR}{_NOT_QTY}",
    re.IGNORECASE,
)
_CONT_PART = re.compile(
    rf"{_CONT_SEP}{_NOT_YEAR}(\d{{2,4}}(?!\d|\.\d)){_NOT_CFR}{_NOT_QTY}", re.IGNORECASE
)
_CONT_PART_SHORT = re.compile(
    rf"{_CONT_SEP}{_NOT_YEAR}(\d{{1,4}}(?!\d|\.\d)){_NOT_CFR}{_NOT_QTY}", re.IGNORECASE
)

# "21 CFR 314.50(d)(1)", "21 C.F.R. § 314.110", "21 CFR Part 314.50", "21 CFR 314"; a standalone
# "§ 601.3" carries no title (the resolver assumes 21 for it, as in FDA letters).
_CFR_SECTION = re.compile(
    rf"(?:{_CFR_PREFIX}\s*(?:[Pp]arts?\s+)?(?:§§?\s*)?|§§?\s*)"
    rf"\d{{1,4}}\.\d+(?:[A-Za-z](?![A-Za-z]))?{_PARA}",
    re.IGNORECASE,
)
_CFR_PART = re.compile(rf"({_CFR_PREFIX})\s*(?:parts?\s+)?{_NUM}", re.IGNORECASE)

# Public aliases: ``resolve.classify`` routes a whole string to cfr/statute only when it
# fullmatches the extractor's own patterns.
CFR_SECTION_PATTERN = _CFR_SECTION
CFR_PART_PATTERN = _CFR_PART

_ICH_CODE = (
    r"[EQSM]\s?\d{1,3}(?:[A-Z](?![A-Za-z])|\s[A-Z](?=\s?\(\s?R\s?\d))?(?:\s?\(\s?R\s?\d\s?\))?"
)
_ICH = re.compile(
    r"(?i:ICH)\s+(?:(?i:(?:harmonised|harmonized)\s+(?:tripartite\s+)?)?"
    r"(?i:guidance|guideline)(?:\s+(?i:for\s+industry))?\s*[:,]?\s+)?" + _ICH_CODE
)
# A list continuation is a bare code: no internal whitespace, so "ICH Q3D, S 25" adds nothing.
_ICH_TIGHT = r"[EQSM]\d{1,3}(?:[A-Z](?![A-Za-z]))?(?:\(R\d\))?"
_ICH_NEXT = re.compile(r"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*/\s*)(" + _ICH_TIGHT + r")(?![\w(])")

_ACT = (
    r"(?:Federal\s+Food,?\s+Drug,?\s+and\s+Cosmetic\s+Act|FD&C\s+Act|FDCA|"
    r"Public\s+Health\s+Service\s+Act|PHS\s+Act)"
)
_SECNUM = r"\d{3}(?:-\d{1,2})?[A-Z]?(?:\([A-Za-z0-9]+\))*"
_STATUTE = re.compile(
    rf"(?:[Ss]ections?\s+{_SECNUM}\s+of\s+the\s+{_ACT}|(?:FD&C|FDCA|PHS)\s+Act\s+[Ss]ections?\s+{_SECNUM})"
)

STATUTE_PATTERN = _STATUTE

_GUIDANCE_TRIGGER = re.compile(
    r"(?i:(?:draft\s+)?(?:FDA(?:['\u2019]s)?\s+)?guidances?\s+(?:for\s+industry|entitled|titled)"
    r"|draft\s+(?:FDA\s+)?guidance)\s*[:,\u2014-]?\s*(?:(?i:entitled|titled)\s*[:,]?\s*)?"
)
_OPEN_QUOTES = {'"': '"', "\u201c": "\u201d", "\u2018": "\u2019", "\u00ab": "\u00bb"}
_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
)
_UNQUOTED_END = re.compile(
    r"(?<=\(\d{4}\))|\n\s*\n|\n\s*Reference ID|[.?!](?=\s|$)|[\"\u201d\u2019;]"
    r"|\n\s*(?:The|This|These|We|You|Your|If|In|For|Please|See|FDA)\s"
    rf"|,\s+(?:{_MONTH}\s+)?\d{{4}}|\s+\(\s*{_MONTH}\s*\d{{4}}\s*\)"
    r"|,?\s+(?:available|at|posted|located)\s+(?:at\s+)?[\(<]?https?"
    r"|,?\s+available\s+at\b|\s+\(https?|\s+https?://|,\s+(?:which|that|and|submit|please|we|you|see)\s"
)
_MIN_TITLE = 8


def _unquoted_title(text: str, start: int) -> int | None:
    """End of an unquoted title beginning at ``start``, or ``None`` if it is not a title."""
    if start >= len(text) or not text[start].isupper():
        return None
    m = _UNQUOTED_END.search(text, start)
    end = m.start() if m else len(text)
    # "U.S." style abbreviations: a sentence stop right after a single capital is not one.
    while m and m.group().strip() == "." and re.search(r"(?:^|[\s(.])[A-Z]$", text[start:end]):
        m = _UNQUOTED_END.search(text, m.end())
        end = m.start() if m else len(text)
    return end


def _guidance(text: str) -> Iterator[tuple[int, int]]:
    for m in _GUIDANCE_TRIGGER.finditer(text):
        i = m.end()
        if i >= len(text):
            continue
        if text[i] in _OPEN_QUOTES:
            close = text.find(_OPEN_QUOTES[text[i]], i + 1)
            if close != -1 and close - i - 1 >= _MIN_TITLE:
                yield i + 1, close
            continue
        if text[i] in "*_":
            close = text.find(text[i], i + 1)
            if close != -1 and close - i - 1 >= _MIN_TITLE:
                yield i + 1, close
            continue
        end = _unquoted_title(text, i)
        if end is not None and end - i >= _MIN_TITLE and text[i:end].count(" ") >= 1:
            yield i, end


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Strip surrounding whitespace and trailing ``,`` / ``:``."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ",:"):
        end -= 1
    return start, end


def find_references(text: str) -> list[RawReference]:
    spans: list[tuple[int, int, str, str | None, bool]] = []

    def add(kind: str, start: int, end: int, match: str | None = None, cont: bool = False) -> None:
        start, end = _trim(text, start, end)
        if end > start:
            spans.append((start, end, kind, match, cont))

    def continuations(m: re.Match[str], pattern: re.Pattern[str]) -> None:
        """Emit each bare number chained after a CFR citation, inheriting its title."""
        title = re.match(r"\s*(\d{1,2})\s*C", m.group())
        title_prefix = f"{title.group(1)} CFR " if title and title.group(1) != "21" else ""
        end = m.end()
        while nxt := pattern.match(text, end):
            add("cfr", nxt.start(1), nxt.end(1), title_prefix + nxt.group(1), True)
            end = nxt.end()

    for m in _CFR_SECTION.finditer(text):
        add("cfr", m.start(), m.end())
        continuations(m, _CONT_SECTION)
    for m in _CFR_PART.finditer(text):
        add("cfr", m.start(), m.end())
        has_parts = re.search(r"parts", m.group(), re.IGNORECASE) is not None
        continuations(m, _CONT_PART_SHORT if has_parts else _CONT_PART)
    for m in _ICH.finditer(text):
        add("ich", m.start(), m.end())
        end = m.end()
        while nxt := _ICH_NEXT.match(text, end):  # "ICH Q8(R2), Q9, and Q10"
            add("ich", nxt.start(1), nxt.end(1))
            end = nxt.end()
    for m in _STATUTE.finditer(text):
        add("statute", m.start(), m.end())
    for a, b in _guidance(text):
        add("fda_guidance", a, b)

    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out: list[RawReference] = []
    last_end = -1
    for start, end, kind, match, cont in spans:
        if start < last_end:
            continue
        last_end = end
        stored_end = start + len(text[start : min(end, start + _MAX)].rstrip())  # storage copy only
        out.append(
            RawReference(
                kind=kind,  # type: ignore[arg-type]
                span=CharSpan(start=start, end=stored_end),
                raw=text[start:stored_end],
                match_text=match or text[start:end],
                continuation=cont,
            )
        )
    return out
