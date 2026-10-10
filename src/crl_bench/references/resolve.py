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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from functools import cache
from pathlib import Path

from crl_bench.catalogs.citations import normalize_ich_code
from crl_bench.catalogs.ecfr import CfrSection, EcfrClient, EcfrError, EcfrHistory, parse_section
from crl_bench.catalogs.fda_guidance import load_guidance_records
from crl_bench.catalogs.ich import load_ich_records
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.schemas import (
    CitationStatus,
    GuidanceRecord,
    IchRecord,
    RawReference,
    ResolvedReference,
)

GUIDANCE_THRESHOLD = 0.92
ICH_GAP = 5  # an unlisted ICH base number must exceed the family's catalog maximum by more
# FD&C and PHS Act sections that CRLs actually cite. Exact match only; anything else is unresolved.
STATUTES: dict[str, str] = {
    "505": "FD&C Act 505",
    "505(b)(1)": "FD&C Act 505(b)(1)",
    "505(b)(2)": "FD&C Act 505(b)(2)",
    "505(j)": "FD&C Act 505(j)",
    "351(a)": "PHS Act 351(a)",
    "351(k)": "PHS Act 351(k)",
    "502": "FD&C Act 502",
    "501(a)(2)(b)": "FD&C Act 501(a)(2)(B)",
}

SectionText = Callable[[date, str], CfrSection | None]


@dataclass(frozen=True)
class Catalogs:
    guidance: list[GuidanceRecord]
    ecfr: EcfrHistory
    ich: list[IchRecord]
    # Optional cache-only paragraph lookup (as_of version date, section) -> text, or None.
    section_text: SectionText | None = None


class CatalogsMissingError(RuntimeError):
    pass


def _cache_reader(raw_dir: Path) -> SectionText:
    def read(version_date: date, section: str) -> CfrSection | None:
        path = raw_dir / "ecfr" / f"section-{version_date.isoformat()}-{section}.xml"
        if not path.is_file():
            return None
        return parse_section(section_xml=path.read_bytes(), as_of=version_date)

    return read


def _offline(url: str, headers: object) -> None:
    raise EcfrError(f"not cached: {url}")


def load_catalogs(manifest_dir: Path, raw_dir: Path) -> Catalogs:
    """Load every catalog offline; a missing piece names the command that creates it."""
    try:
        guidance = load_guidance_records(manifest_dir)
    except (SnapshotError, OSError) as exc:
        raise CatalogsMissingError(f"{exc}; run `crl-bench catalog fda-guidance`") from exc
    try:
        ich = load_ich_records(manifest_dir)
    except (SnapshotError, OSError) as exc:
        raise CatalogsMissingError(f"{exc}; run `crl-bench catalog ich`") from exc
    try:
        history = EcfrHistory(EcfrClient(raw_dir, opener=_offline))  # type: ignore[arg-type]
    except EcfrError as exc:
        raise CatalogsMissingError(
            f"eCFR history is not cached ({exc}); run `crl-bench catalog cfr`"
        ) from exc
    return Catalogs(guidance, history, ich, _cache_reader(raw_dir))


def _result(
    ref: RawReference, status: CitationStatus, targets: list[str], reason: str
) -> ResolvedReference:
    return ResolvedReference(ref=ref, status=status, targets=targets, reason=reason)


# ---- CFR ---------------------------------------------------------------------------------

_CFR_BODY = re.compile(r"(\d{3})(?:\.(\d+))?((?:\(\s?[A-Za-z0-9]{1,4}\s?\))*)")


def _resolve_cfr(ref: RawReference, on: date | None, cat: Catalogs) -> ResolvedReference:
    m = _CFR_BODY.search(
        re.sub(r"^.*?(?:CFR|C\.F\.R\.|§§?)\s*", "", ref.raw, flags=re.I) or ref.raw
    )
    if m is None:
        return _result(ref, CitationStatus.UNRESOLVED, [], "no CFR part or section found")
    part, rest, paras = int(m.group(1)), m.group(2), re.sub(r"\s+", "", m.group(3))
    if part not in cat.ecfr.parts:
        return _result(ref, CitationStatus.UNRESOLVED, [], "part not covered")
    if rest is None:
        return _result(ref, CitationStatus.RESOLVED, [f"21 CFR {part}"], "part is covered")
    if on is None:
        return _result(ref, CitationStatus.UNRESOLVED, [], "no date to evaluate eCFR history")
    section = f"{part}.{rest}"
    target = [f"21 CFR {section}"]
    ex = cat.ecfr.exists(section, on)
    if ex.exists is None:
        return _result(ref, CitationStatus.UNRESOLVED, [], "before eCFR history")
    if not ex.exists:
        return _result(
            ref,
            CitationStatus.VERIFIED_INVALID,
            [],
            "section absent from eCFR as of the given date",
        )
    if not paras:
        return _result(
            ref, CitationStatus.RESOLVED, target, "section exists in eCFR as of the given date"
        )
    text = (
        cat.section_text(ex.version_date, section) if cat.section_text and ex.version_date else None
    )
    if text is None:
        return _result(
            ref,
            CitationStatus.RESOLVED,
            target,
            "section-level match; paragraph label not checked (section text not cached)",
        )
    if any(p.label == paras or p.label.startswith(paras) for p in text.paragraphs):
        return _result(ref, CitationStatus.RESOLVED, target, "section and paragraph label found")
    # The paragraph parser is heuristic (roman vs letter labels such as (l) or (i)), so a label
    # it cannot find never downgrades a section that exists.
    return _result(
        ref,
        CitationStatus.RESOLVED,
        target,
        "section-level match; paragraph label not found in parsed section text",
    )


# ---- ICH ---------------------------------------------------------------------------------

_ICH_HEAD = re.compile(
    r"^(?:ICH\s*(?:(?:harmonised|harmonized)\s+(?:tripartite\s+)?)?(?:guidance|guideline)?"
    r"\s*(?:for\s+industry)?[:,]?\s*)?",
    re.I,
)
_ICH_PARTS = re.compile(r"([EQSM])(\d+)([A-Z]?)(\(R\d\))?")


def _resolve_ich(ref: RawReference, cat: Catalogs) -> ResolvedReference:
    squashed = re.sub(r"\s+", "", _ICH_HEAD.sub("", ref.raw.strip(), count=1))
    try:
        code = normalize_ich_code(squashed)
    except ValueError:
        return _result(ref, CitationStatus.UNRESOLVED, [], "not a parsable ICH code")
    m = _ICH_PARTS.fullmatch(code)
    if m is None:  # normalize_ich_code accepts exactly this shape
        return _result(ref, CitationStatus.UNRESOLVED, [], "not a parsable ICH code")
    family, number, suffix, revision = m.group(1), int(m.group(2)), m.group(3), m.group(4)
    base = f"{family}{m.group(2)}{suffix}"
    by_code = {r.code: r for r in cat.ich}

    exact = by_code.get(code)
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


@cache
def normalize_title(title: str) -> str:
    t = title.casefold().replace("&amp;", "&")
    t = re.sub(r"[^\w\s]", " ", t)
    t = " ".join(t.split())
    t = _TAIL.sub("", _DRAFT_LEAD.sub("", _LEAD.sub("", t))).strip()
    return _GFI_TAIL.sub("", t).strip() or t


def _resolve_guidance(ref: RawReference, on: date | None, cat: Catalogs) -> ResolvedReference:
    q = normalize_title(ref.raw)
    if len(q) < 8:
        return _result(ref, CitationStatus.UNRESOLVED, [], "title too short to match")
    clipped = len(ref.raw) >= 120  # extraction caps raw at 120: compare against a title prefix
    scored: list[tuple[float, GuidanceRecord]] = []
    matcher = SequenceMatcher(autojunk=False)
    matcher.set_seq2(q)  # seq2 statistics are cached across the catalog scan
    for rec in cat.guidance:
        t = normalize_title(rec.title)
        if clipped:
            t = t[: len(q)]
        matcher.set_seq1(t)
        # Cheap upper bounds first; ratio() itself is the only authoritative score.
        if matcher.real_quick_ratio() < GUIDANCE_THRESHOLD:
            continue
        if matcher.quick_ratio() < GUIDANCE_THRESHOLD:
            continue
        score = matcher.ratio()
        if score >= GUIDANCE_THRESHOLD:
            scored.append((score, rec))
    if not scored:
        return _result(ref, CitationStatus.UNRESOLVED, [], "no catalog title similar enough")
    best = max(s for s, _ in scored)
    top = [r for s, r in scored if s == best]
    if len(top) > 1 and on is not None:
        dated = [r for r in top if r.issue_date is not None and r.issue_date <= on]
        if dated:
            top = dated
    if len(top) == 1:
        return _result(
            ref, CitationStatus.RESOLVED, [top[0].guidance_id], f"title similarity {best:.3f}"
        )
    ids = sorted({r.guidance_id for r in top})
    return _result(
        ref, CitationStatus.AMBIGUOUS, ids, f"{len(ids)} catalog titles match (best {best:.3f})"
    )


# ---- statutes ------------------------------------------------------------------------------

_STATUTE_SEC = re.compile(r"\d{3}[A-Za-z]?(?:\([A-Za-z0-9]+\))*")


def _resolve_statute(ref: RawReference) -> ResolvedReference:
    m = _STATUTE_SEC.search(ref.raw)
    if m is None:
        return _result(ref, CitationStatus.UNRESOLVED, [], "no statute section found")
    sec = m.group().casefold()
    phs = bool(re.search(r"PHS|Public\s+Health", ref.raw))
    target = STATUTES.get(sec)
    if target is None or target.startswith("PHS") != phs:
        return _result(ref, CitationStatus.UNRESOLVED, [], "section not in the statute table")
    return _result(ref, CitationStatus.RESOLVED, [target], "statute table match")


def resolve(ref: RawReference, letter_date: date | None, catalogs: Catalogs) -> ResolvedReference:
    if ref.kind == "cfr":
        return _resolve_cfr(ref, letter_date, catalogs)
    if ref.kind == "ich":
        return _resolve_ich(ref, catalogs)
    if ref.kind == "fda_guidance":
        return _resolve_guidance(ref, letter_date, catalogs)
    return _resolve_statute(ref)
