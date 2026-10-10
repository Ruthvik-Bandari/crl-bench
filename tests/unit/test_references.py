from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from crl_bench.catalogs.ecfr import EcfrClient, EcfrError, EcfrHistory
from crl_bench.references.extract import find_references
from crl_bench.references.resolve import (
    Catalogs,
    CatalogsMissingError,
    load_catalogs,
    normalize_title,
    resolve,
)
from crl_bench.schemas import CharSpan, CitationStatus, GuidanceRecord, IchRecord, RawReference

S = CitationStatus


def spans(text: str) -> list[tuple[str, str]]:
    refs = find_references(text)
    for r in refs:  # spans index the text exactly
        assert text[r.span.start : r.span.end] == r.raw
    return [(r.kind, r.raw) for r in refs]


# ---- extraction ----------------------------------------------------------------------------


def test_cfr_patterns_with_offsets() -> None:
    text = "Per 21 CFR 314.50(d)(1), 21 C.F.R. § 314.110, § 601.3 and 21 CFR 314."
    refs = find_references(text)
    assert [(r.kind, r.raw) for r in refs] == [
        ("cfr", "21 CFR 314.50(d)(1)"),
        ("cfr", "21 C.F.R. § 314.110"),
        ("cfr", "§ 601.3"),
        ("cfr", "21 CFR 314"),
    ]
    assert (refs[0].span.start, refs[0].span.end) == (4, 23)
    assert text[refs[3].span.start : refs[3].span.end] == "21 CFR 314"


def test_cfr_part_lists() -> None:
    assert spans("21 CFR parts 210 and 211.") == [("cfr", "21 CFR parts 210"), ("cfr", "211")]
    assert spans("21 CFR Part \n211") == [("cfr", "21 CFR Part \n211")]


def test_ich_patterns_including_ocr_spacing() -> None:
    text = "ICH Q1A(R2), ICH E9(R1), ICH M7, ICH Q 3 B (R 2) and ICH\nguidance for industry Q3B(R2)"
    got = spans(text)
    assert got[:3] == [("ich", "ICH Q1A(R2)"), ("ich", "ICH E9(R1)"), ("ich", "ICH M7")]
    assert got[3][0] == "ich"
    assert got[3][1].startswith("ICH Q")
    assert got[-1] == ("ich", "ICH\nguidance for industry Q3B(R2)")


def test_statute_patterns() -> None:
    text = (
        "section 505(b)(2) of the FD&C Act and PHS Act section 351(a); "
        "Section 351(k) of the Public Health Service Act"
    )
    assert spans(text) == [
        ("statute", "section 505(b)(2) of the FD&C Act"),
        ("statute", "PHS Act section 351(a)"),
        ("statute", "Section 351(k) of the Public Health Service Act"),
    ]


def test_guidance_quoted_italic_and_sentence_delimited() -> None:
    text = (
        "see the guidance for industry, “Formal Meetings Between FDA and Sponsors,” May 2009. "
        "Also draft guidance *Pediatric Study Plans Content* here. "
        "We follow guidance for industry Nasal Spray Products Chemistry Manufacturing, "
        "available at https://www.fda.gov/x. Next sentence."
    )
    assert spans(text) == [
        ("fda_guidance", "Formal Meetings Between FDA and Sponsors"),
        ("fda_guidance", "Pediatric Study Plans Content"),
        ("fda_guidance", "Nasal Spray Products Chemistry Manufacturing"),
    ]


def test_guidance_wrapped_line_and_clip() -> None:
    text = "guidance titled “" + "Word " * 40 + "end”"
    (ref,) = find_references(text)
    assert len(ref.raw) <= 120
    assert text[ref.span.start : ref.span.end] == ref.raw
    wrapped = "draft guidance for industry Formal\nMeetings Between the FDA and Sponsors.\nThe next"
    assert spans(wrapped) == [("fda_guidance", "Formal\nMeetings Between the FDA and Sponsors")]


def test_guidance_ends_at_next_sentence_starter_and_us_abbrev() -> None:
    assert spans("guidance for industry Formal Meetings Between FDA and Sponsors\nThe drug") == [
        ("fda_guidance", "Formal Meetings Between FDA and Sponsors")
    ]
    assert spans("guidance for industry Product Title and Initial U.S. Approval. Next.") == [
        ("fda_guidance", "Product Title and Initial U.S. Approval")
    ]


def test_no_false_positives() -> None:
    assert find_references("The guidance is attached. Section 12 of the report; page 314.") == []


# ---- catalogs fixture ----------------------------------------------------------------------


def _versions(rows: list[tuple[str, str, bool]]) -> bytes:
    return json.dumps(
        {
            "content_versions": [
                {"identifier": i, "date": d, "removed": r, "type": "section"} for i, d, r in rows
            ]
        }
    ).encode()


def _boom(url: str, headers: object) -> None:
    raise EcfrError("offline")


def make_history(tmp_path: Path) -> EcfrHistory:
    cache = tmp_path / "ecfr"
    cache.mkdir()
    (cache / "versions-title-21-part-314.json").write_bytes(
        _versions(
            [
                ("314.50", "2016-12-23", False),
                ("314.110", "2016-12-23", False),
                ("314.999", "2020-01-01", False),  # only exists after 2018
            ]
        )
    )
    (cache / "versions-title-21-part-601.json").write_bytes(
        _versions([("601.3", "2016-12-23", False)])
    )
    return EcfrHistory(EcfrClient(tmp_path, opener=_boom), parts=(314, 601))  # type: ignore[arg-type]


def rec(gid: str, title: str, issued: str | None = None) -> GuidanceRecord:
    return GuidanceRecord(
        guidance_id=gid,
        title=title,
        status="final",
        issue_date=date.fromisoformat(issued) if issued else None,
        docket=None,
        center=[],
        office=[],
        communication_type=None,
        page_url=f"https://www.fda.gov/{gid}",
        pdf_url=None,
    )


def ich(code: str, verified: bool = True) -> IchRecord:
    version = code[code.index("(") + 1 : -1] if "(" in code else None
    return IchRecord(
        code=code,
        family=code[0],  # type: ignore[arg-type]
        title="t",
        version=version,
        pdf_url="https://database.ich.org/x.pdf" if verified else None,
        pdf_sha256="0" * 64 if verified else None,
        verified=verified,
    )


@pytest.fixture
def cat(tmp_path: Path) -> Catalogs:
    return Catalogs(
        guidance=[
            rec(
                "formal",
                "Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products: "
                "Guidance for Industry",
                "2017-12-01",
            ),
            rec("dup-old", "Same Title Duplicated Guidance Document Name", "2010-01-01"),
            rec("dup-new", "Same Title Duplicated Guidance Document Name", "2020-01-01"),
            rec("twin-a", "Twin Document Alpha Of Some Long Name Here"),
            rec("twin-b", "Twin Document Alpha Of Some Long Name Here"),
        ],
        ecfr=make_history(tmp_path),
        ich=[
            ich("Q1A(R2)"),
            ich("Q1B"),
            ich("Q3C(R5)", verified=False),
            ich("Q3C(R8)"),
            ich("Q3C(R9)"),
            ich("M7(R1)", verified=False),
            ich("M7(R2)"),
            ich("E14"),
            ich("E9"),
            ich("E9(R1)"),
            ich("Q14"),
            ich("Q11", verified=False),
        ],
    )


def ref(kind: str, raw: str) -> RawReference:
    return RawReference(kind=kind, span=CharSpan(start=0, end=len(raw)), raw=raw)  # type: ignore[arg-type]


D = date(2020, 6, 1)


# ---- CFR -----------------------------------------------------------------------------------


def test_cfr_statuses(cat: Catalogs) -> None:
    r = resolve(ref("cfr", "21 CFR 314.50(d)(1)"), D, cat)
    assert r.status is S.RESOLVED
    assert r.targets == ["21 CFR 314.50"]
    assert "paragraph label not checked" in r.reason  # no cached section text injected
    assert resolve(ref("cfr", "21 CFR 314.50"), D, cat).status is S.RESOLVED
    assert resolve(ref("cfr", "§ 601.3"), D, cat).status is S.RESOLVED
    part = resolve(ref("cfr", "21 CFR 314"), D, cat)
    assert part.status is S.RESOLVED
    assert part.targets == ["21 CFR 314"]
    assert resolve(ref("cfr", "211"), D, cat).reason == "part not covered"


def test_cfr_absent_section_is_verified_invalid_as_of_date(cat: Catalogs) -> None:
    after = resolve(ref("cfr", "21 CFR 314.999"), date(2020, 6, 1), cat)
    assert after.status is S.RESOLVED
    before = resolve(ref("cfr", "21 CFR 314.999"), date(2018, 6, 1), cat)
    assert before.status is S.VERIFIED_INVALID
    assert resolve(ref("cfr", "21 CFR 314.7777"), D, cat).status is S.VERIFIED_INVALID


def test_cfr_before_history_and_uncovered_part_never_invalid(cat: Catalogs) -> None:
    early = resolve(ref("cfr", "21 CFR 314.999"), date(2010, 1, 1), cat)
    assert early.status is S.UNRESOLVED
    assert early.reason == "before eCFR history"
    unc = resolve(ref("cfr", "21 CFR 820.30"), D, cat)
    assert unc.status is S.UNRESOLVED
    assert unc.reason == "part not covered"
    assert resolve(ref("cfr", "21 CFR 314.50"), None, cat).status is S.UNRESOLVED


def test_cfr_paragraph_check_with_injected_section_text(cat: Catalogs) -> None:
    from crl_bench.catalogs.ecfr import CfrParagraph, CfrSection

    sec = CfrSection(
        section_id="314.50",
        as_of=D,
        heading="h",
        paragraphs=[CfrParagraph(label="(d)(1)", text="x")],
    )
    with_text = Catalogs(cat.guidance, cat.ecfr, cat.ich, lambda d, s: sec)
    ok = resolve(ref("cfr", "21 CFR 314.50(d)(1)"), D, with_text)
    assert ok.status is S.RESOLVED
    assert ok.reason == "section and paragraph label found"
    miss = resolve(ref("cfr", "21 CFR 314.50(z)"), D, with_text)
    assert miss.status is S.RESOLVED  # never downgraded
    assert "not found" in miss.reason


# ---- ICH -----------------------------------------------------------------------------------


def test_ich_exact_and_bare_single(cat: Catalogs) -> None:
    r = resolve(ref("ich", "ICH Q1A (R2)"), D, cat)
    assert r.status is S.RESOLVED
    assert r.targets == ["Q1A(R2)"]
    assert resolve(ref("ich", "ICH Q1A"), D, cat).targets == ["Q1A(R2)"]  # one revision
    assert resolve(ref("ich", "ICH Q1B"), D, cat).status is S.RESOLVED
    assert resolve(ref("ich", "ICH E9"), D, cat).targets == ["E9"]  # exact bare entry wins


def test_ich_bare_with_revisions_is_ambiguous(cat: Catalogs) -> None:
    r = resolve(ref("ich", "ICH Q3C"), D, cat)
    assert r.status is S.AMBIGUOUS
    assert r.targets == ["Q3C(R8)", "Q3C(R9)"]
    assert "Q3C(R5)" not in r.targets  # unverified entries are never targets


def test_ich_superseded_revision_and_unverified_are_unresolved(cat: Catalogs) -> None:
    gone = resolve(ref("ich", "ICH M7(R3)"), D, cat)
    assert gone.status is S.UNRESOLVED
    assert gone.reason == "revision not in current ICH catalog"
    unv = resolve(ref("ich", "ICH Q3C(R5)"), D, cat)
    assert unv.status is S.UNRESOLVED
    assert unv.reason == "catalog entry unverified"
    assert resolve(ref("ich", "ICH Q11"), D, cat).reason == "catalog entry unverified"


def test_ich_invalid_only_far_beyond_family_numbering(cat: Catalogs) -> None:
    assert resolve(ref("ich", "ICH Q99"), D, cat).status is S.VERIFIED_INVALID
    assert resolve(ref("ich", "ICH E200"), D, cat).status is S.VERIFIED_INVALID
    near = resolve(ref("ich", "ICH Q16"), D, cat)  # max Q is 14; 16 <= 14 + 5
    assert near.status is S.UNRESOLVED
    assert near.reason == "code not in ICH catalog"
    assert resolve(ref("ich", "ICH Q19"), D, cat).status is S.UNRESOLVED
    assert resolve(ref("ich", "ICH Q20"), D, cat).status is S.VERIFIED_INVALID
    assert resolve(ref("ich", "ICH Q99(R1)"), D, cat).status is S.VERIFIED_INVALID


# ---- FDA guidance --------------------------------------------------------------------------


def test_guidance_resolves_despite_case_punctuation_and_suffix(cat: Catalogs) -> None:
    r = resolve(
        ref(
            "fda_guidance",
            "formal meetings between the FDA and Sponsors or Applicants of PDUFA Products",
        ),
        D,
        cat,
    )
    assert r.status is S.RESOLVED
    assert r.targets == ["formal"]
    wrapped = "Formal\nMeetings Between the FDA, and Sponsors or Applicants of PDUFA Products"
    assert resolve(ref("fda_guidance", wrapped), D, cat).targets == ["formal"]


def test_guidance_wrong_title_is_unresolved_never_invalid(cat: Catalogs) -> None:
    r = resolve(
        ref(
            "fda_guidance",
            "Formal Meetings Between the FDA and Regulators of Totally Different Things",
        ),
        D,
        cat,
    )
    assert r.status is S.UNRESOLVED
    assert (
        resolve(
            ref("fda_guidance", "Completely Invented Guidance Title Nobody Wrote"), D, cat
        ).status
        is S.UNRESOLVED
    )


def test_guidance_ties_prefer_issue_date_on_or_before_letter_date(cat: Catalogs) -> None:
    raw = "Same Title Duplicated Guidance Document Name"
    assert resolve(ref("fda_guidance", raw), date(2015, 1, 1), cat).targets == ["dup-old"]
    both = resolve(ref("fda_guidance", raw), date(2021, 1, 1), cat)
    assert both.status is S.AMBIGUOUS
    assert both.targets == ["dup-new", "dup-old"]
    twins = resolve(ref("fda_guidance", "Twin Document Alpha Of Some Long Name Here"), D, cat)
    assert twins.status is S.AMBIGUOUS
    assert twins.targets == ["twin-a", "twin-b"]


def test_normalize_title() -> None:
    assert normalize_title("Guidance for Industry | Foo, Bar!") == "foo bar"
    assert normalize_title("Draft Guidance for Industry: Foo Bar; Availability") == "foo bar"
    assert normalize_title("Foo Bar: Guidance for Industry") == "foo bar"


# ---- statutes ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "status", "target"),
    [
        ("section 505(b)(2) of the FD&C Act", S.RESOLVED, "FD&C Act 505(b)(2)"),
        (
            "Section 505(j) of the Federal Food, Drug, and Cosmetic Act",
            S.RESOLVED,
            "FD&C Act 505(j)",
        ),
        ("PHS Act section 351(a)", S.RESOLVED, "PHS Act 351(a)"),
        ("section 501(a)(2)(B) of the FD&C Act", S.RESOLVED, "FD&C Act 501(a)(2)(B)"),
        ("section 351(k) of the FD&C Act", S.UNRESOLVED, None),  # wrong act for that section
        ("section 704(a)(4) of the FD&C Act", S.UNRESOLVED, None),
    ],
)
def test_statutes(cat: Catalogs, raw: str, status: CitationStatus, target: str | None) -> None:
    r = resolve(ref("statute", raw), D, cat)
    assert r.status is status
    assert r.targets == ([target] if target else [])


# ---- loader --------------------------------------------------------------------------------


def test_load_catalogs_names_the_missing_command(tmp_path: Path) -> None:
    with pytest.raises(CatalogsMissingError, match="catalog fda-guidance"):
        load_catalogs(tmp_path / "m", tmp_path / "raw")
