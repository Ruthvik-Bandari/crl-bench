"""Resolve a citation against the official catalogs (D-003 status semantics).

``resolve`` is pure: catalogs arrive as loaded objects and nothing is read or fetched. It takes
a reference and a date, never a letter, so PR 4 can score model-generated citations with it.

* ``verified_invalid`` only for a closed, dated authority: an eCFR section absent from a
  covered part as of the date, or an ICH code whose base number lies beyond anything the
  catalog's family could contain. FDA guidance titles are never ``verified_invalid``.
* ``unresolved`` means "no match found" and is never evidence of a bad citation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from crl_bench.catalogs.citations import normalize_ich_code
from crl_bench.catalogs.ecfr import EcfrClient, EcfrError, EcfrHistory
from crl_bench.catalogs.fda_guidance import load_guidance_records
from crl_bench.catalogs.ich import load_ich_records
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.references.extract import (
    CFR_PART_PATTERN,
    CFR_SECTION_PATTERN,
    STATUTE_PATTERN,
    find_references,
)
from crl_bench.schemas import (
    CfrCatalogMeta,
    CharSpan,
    CitationStatus,
    GuidanceRecord,
    IchRecord,
    RawReference,
    ResolvedReference,
)

GUIDANCE_THRESHOLD = 0.92
GUIDANCE_MARGIN = 0.02  # a winner must beat the runner-up by this much
ICH_GAP = 5  # an unlisted ICH base number must exceed the family's catalog maximum by more
_MAX_RAW = 120
_MAX_QUERY = 2000  # a citation longer than this is never a title; bounds the normalization cache
# FD&C and PHS Act sections that CRLs actually cite. Exact match only; anything else is unresolved.
STATUTES: dict[str, str] = {
    "505": "FD&C Act 505",
    "505(b)(1)": "FD&C Act 505(b)(1)",
    "505(b)(2)": "FD&C Act 505(b)(2)",
    "505(j)": "FD&C Act 505(j)",
    "505-1": "FD&C Act 505-1",  # REMS; the only hyphenated section in the table
    "351(a)": "PHS Act 351(a)",
    "351(k)": "PHS Act 351(k)",
    "502": "FD&C Act 502",
    "501(a)(2)(b)": "FD&C Act 501(a)(2)(B)",
}


@dataclass(frozen=True)
class Catalogs:
    guidance: list[GuidanceRecord]
    ecfr: EcfrHistory
    ich: list[IchRecord]
    ich_by_code: dict[str, IchRecord] = field(init=False, repr=False, compare=False)
    # Catalog-side matching data, computed once per catalog rather than once per query.
    norm_titles: list[str] = field(init=False, repr=False, compare=False)
    discs: list[frozenset[str]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "ich_by_code", {r.code: r for r in self.ich})
        object.__setattr__(self, "norm_titles", [normalize_title(r.title) for r in self.guidance])
        object.__setattr__(self, "discs", [discriminators(r.title) for r in self.guidance])


class CatalogsMissingError(RuntimeError):
    pass


def _offline(url: str, headers: object) -> None:
    raise EcfrError(f"not cached: {url}")


def load_catalogs(manifest_dir: Path, catalog_dir: Path) -> Catalogs:
    """Load every catalog offline from committed files; a missing piece names its command.

    The eCFR history is read from ``catalog_dir/ecfr`` and must hash to the ``versions_sha256``
    pinned by the frozen CFR catalog meta; a tampered or drifted file raises ``SnapshotError``.
    """
    try:
        guidance = load_guidance_records(manifest_dir)
    except (SnapshotError, OSError) as exc:
        raise CatalogsMissingError(f"{exc}; run `crl-bench catalog fda-guidance`") from exc
    try:
        ich = load_ich_records(manifest_dir)
    except (SnapshotError, OSError) as exc:
        raise CatalogsMissingError(f"{exc}; run `crl-bench catalog ich`") from exc
    metas = sorted(manifest_dir.glob("catalog-cfr-*.meta.json"))
    if len(metas) != 1:
        raise CatalogsMissingError(
            f"expected exactly one frozen CFR catalog meta in {manifest_dir}, found {len(metas)}; "
            "run `crl-bench catalog cfr`"
        )
    meta = CfrCatalogMeta.model_validate_json(metas[0].read_text("utf-8"))
    try:
        history = EcfrHistory(
            EcfrClient(catalog_dir, opener=_offline),  # type: ignore[arg-type]
            fetch_date=meta.fetch_date,
        )
    except EcfrError as exc:
        raise CatalogsMissingError(
            f"eCFR history is missing from {catalog_dir / 'ecfr'} ({exc}); restore the committed "
            "files or run `crl-bench catalog cfr`"
        ) from exc
    if history.versions_sha256 != meta.versions_sha256:
        changed = sorted(
            p
            for p in meta.versions_sha256.keys() | history.versions_sha256.keys()
            if meta.versions_sha256.get(p) != history.versions_sha256.get(p)
        )
        raise SnapshotError(
            f"eCFR history under {catalog_dir / 'ecfr'} does not match {metas[0].name} "
            f"(parts {changed}); restore the committed files"
        )
    return Catalogs(guidance, history, ich)


def _result(
    ref: RawReference, status: CitationStatus, targets: list[str], reason: str
) -> ResolvedReference:
    return ResolvedReference(ref=ref, status=status, targets=targets, reason=reason)


# ---- CFR ---------------------------------------------------------------------------------

_CFR_BODY = re.compile(
    r"^\s*(?:(\d{1,2})\s*C\.?\s*F\.?\s*R\.?)?\s*(?:parts?\s+)?(?:§§?\s*)?"
    r"(\d{1,4})(?:\.(\d+)([A-Za-z]?))?((?:\(\s?[A-Za-z0-9]{1,4}\s?\))*)",
    re.IGNORECASE,
)


def _resolve_cfr(ref: RawReference, text: str, on: date | None, cat: Catalogs) -> ResolvedReference:
    m = _CFR_BODY.match(text)
    if m is None:
        return _result(ref, CitationStatus.UNRESOLVED, [], "no CFR part or section found")
    title, part, rest, suffix, paras = (
        m.group(1),
        int(m.group(2)),
        m.group(3),
        m.group(4),
        m.group(5),
    )
    if title is not None and int(title) != 21:  # a bare "§" in an FDA letter means title 21
        return _result(ref, CitationStatus.UNRESOLVED, [], "title not covered")
    if part not in cat.ecfr.parts:
        return _result(ref, CitationStatus.UNRESOLVED, [], "part not covered")
    if rest is None:
        return _result(ref, CitationStatus.RESOLVED, [f"21 CFR {part}"], "part is covered")
    if suffix:
        return _result(ref, CitationStatus.UNRESOLVED, [], "section suffix not recognized")
    if on is None:
        return _result(ref, CitationStatus.UNRESOLVED, [], "no date to evaluate eCFR history")
    section = f"{part}.{rest.lstrip('0') or '0'}"  # "600.03" and "314.050" name 600.3, 314.50
    ex = cat.ecfr.exists(section, on)
    if ex.exists is None:
        why = "after catalog freeze" if ex.after_freeze else "before eCFR history"
        return _result(ref, CitationStatus.UNRESOLVED, [], why)
    if not ex.exists:
        return _result(
            ref,
            CitationStatus.VERIFIED_INVALID,
            [],
            "section absent from eCFR as of the given date",
        )
    reason = "paragraph not checked" if paras else "section exists in eCFR as of the given date"
    if ex.after_freeze:
        reason = "section exists in eCFR as of the catalog freeze (date after freeze)"
        if paras:
            reason += "; paragraph not checked"
    elif ex.clamped:  # a letter dated before the part's eCFR history
        reason = (
            "section exists in the earliest available eCFR version "
            f"({ex.as_of.isoformat()}); the date precedes eCFR history"
        )
        if paras:
            reason += "; paragraph not checked"
    return _result(ref, CitationStatus.RESOLVED, [f"21 CFR {section}"], reason)


# ---- ICH ---------------------------------------------------------------------------------

_ICH_HEAD = re.compile(
    r"^(?:ICH\s*(?:(?:harmonised|harmonized)\s+(?:tripartite\s+)?)?(?:guidance|guideline)?"
    r"\s*(?:for\s+industry)?[:,]?\s*)?",
    re.I,
)
_ICH_PARTS = re.compile(r"([EQSM])(\d+)([A-Z]?)(\(R\d\))?")


def _resolve_ich(ref: RawReference, text: str, cat: Catalogs) -> ResolvedReference:
    squashed = re.sub(r"\s+", "", _ICH_HEAD.sub("", text.strip(), count=1))
    try:
        code = normalize_ich_code(squashed)
    except ValueError:
        return _result(ref, CitationStatus.UNRESOLVED, [], "not a parsable ICH code")
    m = _ICH_PARTS.fullmatch(code)
    if m is None:  # normalize_ich_code accepts exactly this shape
        return _result(ref, CitationStatus.UNRESOLVED, [], "not a parsable ICH code")
    family, number, suffix, revision = m.group(1), int(m.group(2)), m.group(3), m.group(4)
    base = f"{family}{m.group(2)}{suffix}"

    exact = cat.ich_by_code.get(code)
    if exact is not None:
        if exact.verified:
            return _result(ref, CitationStatus.RESOLVED, [exact.code], "exact code in ICH catalog")
        return _result(ref, CitationStatus.UNRESOLVED, [], "catalog entry unverified")

    same_base = [r for r in cat.ich if r.code == base or r.code.startswith(base + "(R")]
    if revision is None and len(same_base) >= 2:
        targets = sorted(r.code for r in same_base if r.verified)
        skipped = sorted(r.code for r in same_base if not r.verified)
        reason = f"code has {len(same_base)} revisions in the catalog"
        if skipped:
            reason += f"; unverified entries not offered: {skipped}"
        if not targets:
            return _result(ref, CitationStatus.UNRESOLVED, [], "catalog entry unverified")
        if len(targets) == 1:  # D-014: ambiguity needs several verified revisions
            return _result(ref, CitationStatus.RESOLVED, targets, reason)
        return _result(ref, CitationStatus.AMBIGUOUS, targets, reason)
    if revision is None and len(same_base) == 1:  # a single revision: the code is its base
        only = same_base[0]
        if only.verified:
            return _result(ref, CitationStatus.RESOLVED, [only.code], "single revision in catalog")
        return _result(ref, CitationStatus.UNRESOLVED, [], "catalog entry unverified")
    if same_base:
        return _result(ref, CitationStatus.UNRESOLVED, [], "revision not in current ICH catalog")

    numbers = [
        int(n.group(1))
        for r in cat.ich
        if r.family == family and (n := re.match(r"[EQSM](\d+)", r.code))
    ]
    if numbers and number > max(numbers) + ICH_GAP:
        if not re.search(r"ICH", text, re.I):  # a list continuation ("ICH M7, M50")
            return _result(ref, CitationStatus.UNRESOLVED, [], "continuation code not in catalog")
        return _result(
            ref,
            CitationStatus.VERIFIED_INVALID,
            [],
            f"family {family} numbering stops near {max(numbers)}; {base} cannot exist",
        )
    return _result(ref, CitationStatus.UNRESOLVED, [], "code not in ICH catalog")


# ---- FDA guidance --------------------------------------------------------------------------

_LEAD = re.compile(r"^(?:draft\s+)?(?:fda\s+)?guidance\s+for\s+industry\b\s*")
_DRAFT_LEAD = re.compile(r"^draft\s+guidance\b\s*")
_TAIL = re.compile(r"\s*;?\s*availability$")
# Catalog titles often end ": Guidance for Industry" where letters cite the bare title.
_GFI_TAIL = re.compile(r"\s*(?:draft\s+)?guidance(?:\s+for\s+industry)?$")
_ROMAN = re.compile(r"^(?:XX|X?(?:IX|IV|V?I{0,3}))$")


@lru_cache(maxsize=4096)
def normalize_title(title: str) -> str:
    t = title.casefold().replace("&amp;", "&")
    t = re.sub(r"[^\w\s]", " ", t)
    t = " ".join(t.split())
    t = _TAIL.sub("", _DRAFT_LEAD.sub("", _LEAD.sub("", t))).strip()
    return _GFI_TAIL.sub("", t).strip() or t


@lru_cache(maxsize=4096)
def discriminators(title: str) -> frozenset[str]:
    """Tokens that separate sibling guidances: digit tokens, roman numerals, acronyms.

    Computed on the original-case title: "Part I" vs "Part II", "PDUFA" vs "MDUFA", "503A" vs
    "503B", "Q7" vs "Q7A". A trailing plural "s" after capitals ("ANDAs") is ignored.
    """
    out: set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9]+", title):
        if any(c.isdigit() for c in tok):
            out.add(tok.casefold())
        elif tok.isupper() and _ROMAN.fullmatch(tok):
            out.add("rom:" + tok)
        elif sum(c.isupper() for c in tok) >= 2:
            out.add(re.sub(r"(?<=[A-Z])s$", "", tok).casefold())
    return frozenset(out)


def _same_discriminators(query: str, cand: frozenset[str]) -> bool:
    """``cand`` is the catalog title's discriminators (computed on its original case)."""
    if any(c.islower() for c in query) and any(c.isupper() for c in query):
        return discriminators(query) == cand
    # A single-case query (all caps or all lowercase) carries no case signal, so the catalog
    # side decides: every discriminator of the candidate must appear among the query's words
    # (case-insensitively), and the query must not carry a digit token the candidate lacks.
    words = {w.casefold() for w in re.findall(r"[A-Za-z0-9]+", query)}
    words |= {w[:-1] for w in words if w.endswith("s")}  # "ANDAs"
    if not all(d.removeprefix("rom:").casefold() in words for d in cand):
        return False
    return all(w in cand for w in words if any(c.isdigit() for c in w))


_STOPWORDS = frozenset(["the", "a", "an", "of", "for", "and", "or", "in", "on", "to", "with", "by"])


def _only_stopwords_differ(query: str, candidate: str) -> bool:
    """Same words in the same order, give or take articles/prepositions.

    Similarity >= 0.92 alone cannot separate siblings that differ by one word ("Abbreviated" vs
    "Special 510(k) Program", "Allergic" vs "Nonallergic Rhinitis"); any other word difference
    leaves the title unresolved, which is never harmful.
    """
    # Order matters: a transposed title ("Skin Bacterial Acute ...") is not the cited title.
    return [w for w in query.split() if w not in _STOPWORDS] == [
        w for w in candidate.split() if w not in _STOPWORDS
    ]


_FOOTNOTE = re.compile(r"(?<=[A-Za-z])\d{1,2}$")


def _resolve_guidance(
    ref: RawReference, text: str, on: date | None, cat: Catalogs
) -> ResolvedReference:
    # A "(YYYY)" in the title is part of it ("... Juice HACCP Regulation (2003)"): the year is a
    # discriminator, so dropping it to find a match would resolve to the undated sibling.
    res = _match_guidance(ref, text, on, cat)
    if res.status is CitationStatus.UNRESOLVED and _FOOTNOTE.search(text):
        # A footnote digit glued to the last word ("Products4"). Tried only after the title as
        # written failed, so a title that really ends in digits still matches as itself.
        retry = _match_guidance(ref, _FOOTNOTE.sub("", text), on, cat)
        if retry.status is not CitationStatus.UNRESOLVED:
            return retry
    return res


def _match_guidance(
    ref: RawReference, text: str, on: date | None, cat: Catalogs
) -> ResolvedReference:
    text = text[:_MAX_QUERY]
    q = normalize_title(text)
    if len(q) < 8:
        return _result(ref, CitationStatus.UNRESOLVED, [], "title too short to match")
    matcher = SequenceMatcher(autojunk=False)
    matcher.set_seq2(q)  # seq2 statistics are cached across the catalog scan
    cands: list[tuple[float, str, GuidanceRecord, frozenset[str]]] = []
    for rec, t, disc in zip(cat.guidance, cat.norm_titles, cat.discs, strict=True):
        matcher.set_seq1(t)
        # Cheap upper bounds first; ratio() itself is the only authoritative score.
        if matcher.real_quick_ratio() < GUIDANCE_THRESHOLD:
            continue
        if matcher.quick_ratio() < GUIDANCE_THRESHOLD:
            continue
        score = matcher.ratio()
        if score >= GUIDANCE_THRESHOLD and _only_stopwords_differ(q, t):
            cands.append((score, t, rec, disc))
    if not cands:
        return _result(ref, CitationStatus.UNRESOLVED, [], "no catalog title similar enough")
    survivors = [c[:3] for c in cands if _same_discriminators(text, c[3])]
    if not survivors:
        return _result(
            ref, CitationStatus.UNRESOLVED, [], "similar titles differ in a distinguishing word"
        )
    # Identical normalized titles (draft/final pairs): the one dated on or before the reference
    # date wins only if exactly one is; otherwise they stay tied and the result is ambiguous.
    kept: list[tuple[float, str, GuidanceRecord]] = []
    for norm in dict.fromkeys(c[1] for c in survivors):
        group = [c for c in survivors if c[1] == norm]
        if len(group) > 1 and on is not None:
            dated = [c for c in group if c[2].issue_date is not None and c[2].issue_date <= on]
            if len(dated) == 1:
                group = dated
        kept.extend(group)
    kept.sort(key=lambda c: (-c[0], c[2].guidance_id))
    best = kept[0][0]
    close = [c for c in kept if best - c[0] < GUIDANCE_MARGIN]
    if len(close) == 1:
        return _result(
            ref, CitationStatus.RESOLVED, [close[0][2].guidance_id], f"title similarity {best:.3f}"
        )
    ids = sorted(c[2].guidance_id for c in close)
    return _result(
        ref, CitationStatus.AMBIGUOUS, ids, f"{len(ids)} catalog titles match (best {best:.3f})"
    )


# ---- statutes ------------------------------------------------------------------------------

# A section number stands alone: no digit or hyphen on either side. The hyphen form ("505-1")
# is read as one token and is accepted only when the statute table lists it.
_STATUTE_SEC = re.compile(r"(?<![\d-])\d{3}(?:-\d+)?[A-Za-z]?(?:\([A-Za-z0-9]+\))*(?![\d-])")
_FDC_ACT = re.compile(
    r"FD&C|\bFDCA\b|Federal\s+Food,?\s+Drug,?\s+and\s+Cosmetic(?:\s+Act)?", re.IGNORECASE
)
_PHS_ACT = re.compile(r"\bPHS\b|Public\s+Health\s+Service", re.IGNORECASE)
_KNOWN_ACT = re.compile(
    r"Federal\s+Food,?\s+Drug,?\s+and\s+Cosmetic\s+Act|FD&C\s+Act|\bFDCA\b"
    r"|Public\s+Health\s+Service\s+Act|PHS\s+Act",
    re.IGNORECASE,
)
_ANY_ACT = re.compile(r"\b[A-Z][A-Za-z.&\- ]+ Act\b")
_BARE_ACT = re.compile(r"\bthe\s+Act\b", re.IGNORECASE)
_BARE_ACT_NAMES = frozenset(["The Act", "This Act", "That Act"])


def _resolve_statute(ref: RawReference, text: str) -> ResolvedReference:
    m = _STATUTE_SEC.search(text)
    if m is None:
        return _result(ref, CitationStatus.UNRESOLVED, [], "no statute section found")
    others = [
        a.group() for a in _ANY_ACT.finditer(_KNOWN_ACT.sub(" ", text))
    ]  # any other named Act
    if [a for a in others if a not in _BARE_ACT_NAMES]:
        return _result(ref, CitationStatus.UNRESOLVED, [], "act not covered")
    phs = _PHS_ACT.search(text) is not None
    fdc = _FDC_ACT.search(text) is not None or (_BARE_ACT.search(text) is not None and not phs)
    if phs == fdc:  # no act named, or both
        return _result(ref, CitationStatus.UNRESOLVED, [], "act not identified")
    target = STATUTES.get(m.group().casefold())
    if target is None or target.startswith("PHS") != phs:
        return _result(ref, CitationStatus.UNRESOLVED, [], "section not in the statute table")
    return _result(ref, CitationStatus.RESOLVED, [target], "statute table match")


def resolve(ref: RawReference, letter_date: date | None, catalogs: Catalogs) -> ResolvedReference:
    """Pure: no I/O. Matches on the full citation (``match_text``), never the 120-char copy."""
    text = ref.match_text or ref.raw
    if ref.kind == "fda_guidance" and ref.match_text is None and len(ref.raw) >= _MAX_RAW:
        # e.g. a reference reloaded from JSONL: the storage copy may be a clipped title.
        return _result(
            ref, CitationStatus.UNRESOLVED, [], "title may be clipped; full text unavailable"
        )
    if ref.kind == "cfr":
        return _resolve_cfr(ref, text, letter_date, catalogs)
    if ref.kind == "ich":
        return _resolve_ich(ref, text, catalogs)
    if ref.kind == "fda_guidance":
        return _resolve_guidance(ref, text, letter_date, catalogs)
    return _resolve_statute(ref, text)


def resolve_all(text: str, on: date | None, catalogs: Catalogs) -> list[ResolvedReference]:
    """Find every citation in free text and resolve each ("21 CFR 210.3 and 211.22")."""
    return [resolve(ref, on, catalogs) for ref in find_references(text)]


# ---- free-standing citation strings ---------------------------------------------------------

_MD_LINK = re.compile(r"\[([^\[\]]+)\]\([^()\s]*\)")
_LEAD_NOISE = re.compile(
    r"^(?:see\s+|FDA\s+Guidance\s*:\s*|Guidance\s+for\s+Industry\s*:\s*)", re.I
)
_WRAPS = {"(": ")", "[": "]", "{": "}", "<": ">", '"': '"', "'": "'", "“": "”"}
_WRAPS |= {"\u2018": "\u2019", "\u00ab": "\u00bb"}
_ICH_MARK = re.compile(r"\bICH\b", re.I)
_STATUTE_FULL = re.compile(STATUTE_PATTERN.pattern, re.IGNORECASE)
_LOOSE_STATUTE = re.compile(r"\b[Ss]ections?\s+\d{3}")


def _unwrap(s: str) -> str:
    """Drop one pair of brackets or quotes that encloses the whole string."""
    if len(s) < 2 or _WRAPS.get(s[0]) != s[-1]:
        return s
    inner = s[1:-1]
    if s[0] in "\"'":
        return inner.strip() if s[0] not in inner else s
    depth = 0
    for ch in inner:
        depth += ch == s[0]
        depth -= ch == s[-1]
        if depth < 0:  # the opening bracket closed early: not one enclosing pair
            return s
    return inner.strip() if depth == 0 else s


def _clean(raw: str) -> str:
    """Pre-normalize a free-standing citation: NFKC, no markdown/quotes/prefixes/trailing stops."""
    s = unicodedata.normalize("NFKC", raw)
    s = _MD_LINK.sub(r"\1", s)
    s = re.sub(r"[*`]+", "", s)
    s = re.sub(r"^(_+)(\S.*?)\1$", r"\2", s)  # _italic_ (a title may itself contain "_")
    s = " ".join(s.split())
    while True:
        before = s
        s = _unwrap(s)
        s = _LEAD_NOISE.sub("", s).strip()
        s = s.rstrip(".,;:").rstrip()
        if s == before:
            return s


def classify(raw: str) -> str:
    """Kind of a free-standing citation string.

    Only a string that is, whole, a CFR or statute citation (the extractor's own patterns,
    after stripping "See", markdown, quotes and a trailing stop) is routed to ``cfr`` or
    ``statute``; a guidance title that merely mentions "21 CFR 314.50" or "Section 503A ...
    Act" is a guidance string. "ICH" with a parsable code means ich. Bare "314.999", "E99" or
    "S 30" are guidance strings, so they can never come out verified_invalid.
    """
    s = _clean(raw)
    if CFR_SECTION_PATTERN.fullmatch(s) or CFR_PART_PATTERN.fullmatch(s):
        return "cfr"
    if _STATUTE_FULL.fullmatch(s):
        return "statute"
    if _ICH_MARK.search(s):
        try:
            normalize_ich_code(re.sub(r"\s+", "", _ICH_HEAD.sub("", s, count=1)))
        except ValueError:
            pass
        else:
            return "ich"
    return "fda_guidance"


def _embedded_note(text: str, on: date | None, cat: Catalogs) -> str:
    """How the CFR or statute citation inside an unresolved guidance string resolves."""
    inner = [r for r in find_references(text) if r.kind in ("cfr", "statute")]
    if inner:
        ref = inner[0]
    elif _LOOSE_STATUTE.search(text) and re.search(r"\bAct\b", text):
        ref = RawReference(
            kind="statute",
            span=CharSpan(start=0, end=len(text)),
            raw=text[:_MAX_RAW],
            match_text=text,
        )
    else:
        return ""
    res = resolve(ref, on, cat)
    return f"; embedded {ref.kind} citation {ref.raw[:60]!r}: {res.status.value} ({res.reason})"


def resolve_text(
    raw: str, on: date | None, catalogs: Catalogs, kind: str | None = None
) -> ResolvedReference:
    """Resolve a citation string that did not come from a letter (e.g. a model's output).

    ``raw`` is pre-normalized (see ``_clean``). It is truncated to 120 characters only for the
    stored field; matching uses all of it. A string that is a guidance title which merely
    contains a CFR or statute citation is matched as a guidance title, and the embedded
    citation's status is added to ``reason`` without ever changing the status.
    """
    text = _clean(raw)
    if not text:
        ref = RawReference(
            kind=kind or "fda_guidance",  # type: ignore[arg-type]
            span=CharSpan(start=0, end=7),
            raw="(empty)",
        )
        return _result(ref, CitationStatus.UNRESOLVED, [], "empty citation")
    kind = kind or classify(text)
    stored = text[:_MAX_RAW].rstrip()
    ref = RawReference(
        kind=kind,  # type: ignore[arg-type]
        span=CharSpan(start=0, end=len(stored)),
        raw=stored,
        match_text=text,
    )
    res = resolve(ref, on, catalogs)
    if kind == "fda_guidance" and res.status is CitationStatus.UNRESOLVED:
        note = _embedded_note(text, on, catalogs)
        if note:
            res = _result(ref, res.status, res.targets, res.reason + note)
    return res
