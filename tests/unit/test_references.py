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
    classify,
    load_catalogs,
    normalize_title,
    resolve,
    resolve_all,
    resolve_text,
)
from crl_bench.schemas import CharSpan, CitationStatus, GuidanceRecord, IchRecord, RawReference
from tests.conftest import CommittedGuidance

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
                ("314.999", "2020-01-01", False),  # only exists in 2020
                ("314.999", "2021-01-01", True),
            ]
        )
    )
    (cache / "versions-title-21-part-601.json").write_bytes(
        _versions([("601.3", "2016-12-23", False)])
    )
    (cache / "versions-title-21-part-201.json").write_bytes(
        _versions([("201.17", "2016-11-29", False), ("201.18", "2016-11-29", False)])
    )
    return EcfrHistory(EcfrClient(tmp_path, opener=_boom), parts=(201, 314, 601))  # type: ignore[arg-type]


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
    return build_cat(tmp_path)


def build_cat(tmp_path: Path) -> Catalogs:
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
    assert r.reason == "paragraph not checked"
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


def test_clamped_pre_history_resolution_says_so(cat: Catalogs) -> None:
    """A date before the part's eCFR history is clamped, and the reason must not claim otherwise."""
    on = date(2005, 1, 1)
    r = resolve(ref("cfr", "21 CFR 314.50"), on, cat)
    assert r.status is S.RESOLVED
    assert "earliest available eCFR version" in r.reason
    assert "precedes eCFR history" in r.reason
    assert "as of the given date" not in r.reason
    assert r.reason.endswith("paragraph not checked") is False
    p = resolve(ref("cfr", "21 CFR 314.50(d)(1)"), on, cat)
    assert p.reason.endswith("paragraph not checked")
    assert "earliest available" in p.reason
    # an unclamped date keeps the plain wording
    assert resolve(ref("cfr", "21 CFR 314.50"), D, cat).reason.endswith("as of the given date")


def test_resolve_is_pure_no_disk_io(cat: Catalogs, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise AssertionError("resolve() touched the disk")

    monkeypatch.setattr(Path, "read_bytes", boom)
    monkeypatch.setattr(Path, "read_text", boom)
    monkeypatch.setattr(Path, "open", boom)
    monkeypatch.setattr("builtins.open", boom)
    for kind, raw in [
        ("cfr", "21 CFR 314.50(d)(1)"),
        ("ich", "ICH Q1A(R2)"),
        (
            "fda_guidance",
            "Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products",
        ),
        ("statute", "section 505(j) of the FD&C Act"),
    ]:
        assert resolve(ref(kind, raw), D, cat).status is S.RESOLVED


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


# ---- fix round 1 ---------------------------------------------------------------------------

OTHER_TITLES = ["40 CFR § 211.500", "42 C.F.R. § 600.999", "45 CFR §§ 314.999"]


@pytest.mark.parametrize("raw", OTHER_TITLES)
def test_other_cfr_titles_are_never_invalid(cat: Catalogs, raw: str) -> None:
    (found,) = find_references(f"see {raw} here")
    assert found.raw == raw
    for r in (resolve(found, D, cat), resolve_text(raw, D, cat)):
        assert r.status is S.UNRESOLVED
        assert r.reason == "title not covered"


def test_cfr_part_keyword_before_a_section(cat: Catalogs) -> None:
    assert spans("21 CFR Part 820.198") == [("cfr", "21 CFR Part 820.198")]
    assert spans("21 CFR part 1271.80(d)") == [("cfr", "21 CFR part 1271.80(d)")]
    assert resolve_text("21 CFR part 1271.80(d)", D, cat).reason == "part not covered"
    inv = resolve_text("21 CFR Part 314.999", date(2024, 6, 1), cat)
    assert inv.status is S.VERIFIED_INVALID  # not a part-level pass for an invented section
    (found,) = find_references("21 CFR Part 314.999")
    assert resolve(found, date(2018, 1, 1), cat).status is S.VERIFIED_INVALID


def test_cfr_short_parts_and_suffix(cat: Catalogs) -> None:
    got = spans("21 CFR part 4, 21 CFR 25, 21 CFR 1271 and 21 CFR 314.50a")
    assert got == [
        ("cfr", "21 CFR part 4"),
        ("cfr", "21 CFR 25"),
        ("cfr", "21 CFR 1271"),
        ("cfr", "21 CFR 314.50a"),
    ]
    assert resolve_text("21 CFR 25", D, cat).status is S.UNRESOLVED
    r = resolve_text("21 CFR 314.50a", D, cat)
    assert (r.status, r.reason) == (S.UNRESOLVED, "section suffix not recognized")


def test_cfr_part_list_of_another_title_inherits_the_title() -> None:
    refs = find_references("40 CFR parts 210 and 211")
    assert [(r.raw, r.match_text) for r in refs] == [
        ("40 CFR parts 210", "40 CFR parts 210"),
        ("211", "40 CFR 211"),
    ]


def test_cfr_continuations_each_checked() -> None:
    assert spans("21 CFR 210.3 and 211.22") == [("cfr", "21 CFR 210.3"), ("cfr", "211.22")]
    assert spans("21 CFR parts 210 and 211") == [("cfr", "21 CFR parts 210"), ("cfr", "211")]
    assert spans("21 CFR 314.50(d), 314.81, and 601.2") == [
        ("cfr", "21 CFR 314.50(d)"),
        ("cfr", "314.81"),
        ("cfr", "601.2"),
    ]
    assert spans("\u00a7\u00a7 314.50 and 314.94") == [
        ("cfr", "\u00a7\u00a7 314.50"),
        ("cfr", "314.94"),
    ]
    assert spans("21 CFR 211.22 or 211.25 through 211.28") == [
        ("cfr", "21 CFR 211.22"),
        ("cfr", "211.25"),
        ("cfr", "211.28"),
    ]
    assert [r.match_text for r in find_references("21 CFR 210.3 and 211.22")] == [
        "21 CFR 210.3",
        "211.22",
    ]


def test_cfr_continuation_negatives() -> None:
    assert spans("Table 3 and 4") == []
    assert spans("21 CFR 314.50 and 21 CFR 601.2, 2024") == [
        ("cfr", "21 CFR 314.50"),
        ("cfr", "21 CFR 601.2"),
    ]
    assert spans("21 CFR 314.50 and 5.5 mg") == [("cfr", "21 CFR 314.50")]


def test_ich_ocr_spacing_exact_offsets() -> None:
    text = "per ICH Q 3 B (R 2) limits"
    (found,) = find_references(text)
    assert found.raw == "ICH Q 3 B (R 2)"
    assert (found.span.start, found.span.end) == (4, 19)


def test_ich_lists_and_guidance_comma() -> None:
    text = "ICH Q8(R2), Q9, and Q10 apply; ICH guidance, Q3D too"
    refs = find_references(text)
    assert [r.raw for r in refs] == ["ICH Q8(R2)", "Q9", "Q10", "ICH guidance, Q3D"]
    assert [(r.span.start, r.span.end) for r in refs[:3]] == [(0, 10), (12, 14), (20, 23)]
    assert all(r.kind == "ich" for r in refs)


def test_resolve_text_classifies_and_uses_the_full_string(cat: Catalogs) -> None:
    assert resolve_text("21 CFR 314.50", D, cat).status is S.RESOLVED
    assert resolve_text("21 CFR 314.999", date(2024, 6, 1), cat).status is S.VERIFIED_INVALID
    q14 = resolve_text("ICH Q14(R1)", D, cat)
    assert q14.ref.kind == "ich"
    assert q14.reason == "revision not in current ICH catalog"
    formal = resolve_text(
        "Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products", D, cat
    )
    assert formal.ref.kind == "fda_guidance"
    assert formal.targets == ["formal"]
    assert resolve_text("section 505(b)(2) of the FD&C Act", D, cat).ref.kind == "statute"
    # A 300-char string: only the stored field is cut; the whole string is matched.
    long = "Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products " + (
        "extra words " * 20
    )
    r = resolve_text(long, D, cat)
    assert len(long) > 250
    assert len(r.ref.raw) <= 120
    assert r.status is S.UNRESOLVED  # the extra words make it a different title
    assert resolve_text("ICH Q3B(R2) Impurities", D, cat, kind="fda_guidance").ref.kind == (
        "fda_guidance"
    )


def sibling_catalog(tmp_path: Path, titles: list[str]) -> Catalogs:
    return Catalogs(
        guidance=[rec(f"g{i}", t) for i, t in enumerate(titles)],
        ecfr=make_history(tmp_path),
        ich=[],
    )


@pytest.mark.parametrize(
    ("query", "catalog"),
    [
        (
            "Pediatric Study Design Part I",
            ["Pediatric Study Design Part II", "Pediatric Study Design Part I"],
        ),
        (
            "Formal Meetings Between the FDA and Sponsors or Applicants of MDUFA Products",
            ["Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products"],
        ),
        (
            "Formal Meetings Between the FDA and Sponsors or Applicants of BsUFA Products",
            ["Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products"],
        ),
        (
            "Compounding Under Section 503B Human Drug Products Guidance",
            ["Compounding Under Section 503A Human Drug Products Guidance"],
        ),
        (
            "Q7 Good Manufacturing Practice Guidance for Active Pharmaceutical Ingredients",
            ["Q7A Good Manufacturing Practice Guidance for Active Pharmaceutical Ingredients"],
        ),
        (
            "Formal Meetings Between the FDA and Sponsors or Applicants of XYZUFA Products",
            ["Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products"],
        ),
    ],
)
def test_sibling_titles_never_resolve_to_the_wrong_document(
    tmp_path: Path, query: str, catalog: list[str]
) -> None:
    cat = sibling_catalog(tmp_path, catalog)
    result = resolve_text(query, D, cat)
    expected = [f"g{i}" for i, t in enumerate(catalog) if t == query]
    assert result.targets == expected or result.status is not S.RESOLVED
    if not expected:
        assert result.status is S.UNRESOLVED


def test_exact_title_wins_over_its_sibling(tmp_path: Path) -> None:
    titles = ["Pediatric Study Design Part II", "Pediatric Study Design Part I"]
    r = resolve_text("Pediatric Study Design Part I", D, sibling_catalog(tmp_path, titles))
    assert (r.status, r.targets) == (S.RESOLVED, ["g1"])


def test_all_caps_query_still_matches(tmp_path: Path) -> None:
    cat = sibling_catalog(tmp_path, ["Formal Meetings Between FDA and Sponsors of PDUFA Products"])
    r = resolve_text("FORMAL MEETINGS BETWEEN FDA AND SPONSORS OF PDUFA PRODUCTS", D, cat)
    assert (r.status, r.targets) == (S.RESOLVED, ["g0"])
    wrong = resolve_text("FORMAL MEETINGS BETWEEN FDA AND SPONSORS OF MDUFA PRODUCTS", D, cat)
    assert wrong.status is S.UNRESOLVED


def test_ich_map_is_precomputed(cat: Catalogs) -> None:
    assert cat.ich_by_code["Q1B"].code == "Q1B"


def test_leave_one_out_over_committed_catalog_siblings(
    tmp_path: Path, committed_guidance: CommittedGuidance
) -> None:
    """Resolving one sibling's exact title with that sibling removed never yields the other."""
    records, pairs = committed_guidance.records, committed_guidance.sibling_pairs
    assert pairs, "the committed catalog is expected to contain sibling titles"
    history = make_history(tmp_path)
    bad: list[tuple[str, str]] = []
    for i, j in pairs:
        for q, other in ((i, j), (j, i)):
            rest = [r for k, r in enumerate(records) if k != q]
            cat = Catalogs(rest, history, [])
            res = resolve_text(records[q].title, None, cat)
            if res.status is S.RESOLVED and records[other].guidance_id in res.targets:
                bad.append((records[q].title, records[other].title))
    assert not bad, bad[:5]


# ---- fix round 2 ---------------------------------------------------------------------------


def _committed_catalog(tmp_path: Path) -> Catalogs:
    from crl_bench.catalogs.fda_guidance import load_guidance_records

    manifest = Path(__file__).resolve().parents[2] / "data" / "manifests"
    return Catalogs(load_guidance_records(manifest), make_history(tmp_path), [])


def _via_extractor(title: str, on: date | None, cat: Catalogs):  # type: ignore[no-untyped-def]
    text = f'See the guidance for industry "{title}" for details.'
    refs = [r for r in find_references(text) if r.kind == "fda_guidance"]
    assert len(refs) == 1
    assert refs[0].match_text == title
    return resolve(refs[0], on, cat)


def test_leave_one_out_through_the_extractor(
    tmp_path: Path, committed_guidance: CommittedGuidance
) -> None:
    cat = _committed_catalog(tmp_path)
    pairs = [
        (committed_guidance.records[i], committed_guidance.records[j])
        for i, j in committed_guidance.sibling_pairs
    ]
    assert pairs
    byid = {r.guidance_id: r for r in cat.guidance}
    bad = []
    for ra, rb in pairs:
        for drop in (ra, rb):
            if '"' in drop.title:
                continue
            sub = Catalogs(
                [r for r in cat.guidance if r.guidance_id != drop.guidance_id],
                cat.ecfr,
                [],
            )
            res = _via_extractor(drop.title, date(2024, 6, 1), sub)
            if res.status is S.RESOLVED and normalize_title(
                byid[res.targets[0]].title
            ) != normalize_title(drop.title):
                bad.append((drop.title, res.targets))
    assert not bad, bad[:5]


def _pair_cases(cat: Catalogs, needle_a: str, needle_b: str) -> None:
    a = next(r for r in cat.guidance if needle_a in r.guidance_id)
    b = next(r for r in cat.guidance if needle_b in r.guidance_id)
    assert _via_extractor(a.title, None, cat).targets == [a.guidance_id]
    for drop, other in ((a, b), (b, a)):
        sub = Catalogs([r for r in cat.guidance if r is not drop], cat.ecfr, [])
        res = _via_extractor(drop.title, None, sub)
        assert other.guidance_id not in res.targets or res.status is not S.RESOLVED


def test_named_sibling_cases_through_the_extractor(tmp_path: Path) -> None:
    cat = _committed_catalog(tmp_path)
    _pair_cases(
        cat,
        "salmonella-species-food-containing-peanut",
        "salmonella-species-food-containing-pistachio",
    )
    _pair_cases(cat, "asca-pilot-program", "conformity-assessment-asca-program")
    _pair_cases(cat, "chronic-hepatitis-c-virus-infection", "lookback-hepatitis-c-virus")


def test_titles_of_119_to_130_chars_resolve_to_themselves(tmp_path: Path) -> None:
    cat = _committed_catalog(tmp_path)
    longish = [r for r in cat.guidance if 119 <= len(r.title) <= 130 and '"' not in r.title]
    assert longish
    for rec in longish:
        res = _via_extractor(rec.title, None, cat)
        assert rec.guidance_id in res.targets, (rec.title, res)
        assert res.status in (S.RESOLVED, S.AMBIGUOUS)


def test_match_text_is_never_serialized() -> None:
    (r,) = find_references('guidance for industry "' + "Word " * 30 + 'end"')
    assert r.match_text is not None
    assert len(r.match_text) > 120
    assert len(r.raw) <= 120
    assert "match_text" not in r.model_dump()
    assert "match_text" not in json.loads(r.model_dump_json())


def test_ich_continuation_rules(cat: Catalogs) -> None:
    assert [r.raw for r in find_references("ICH Q3D, S 25 applies")] == ["ICH Q3D"]
    refs = find_references("ICH M7, M50")
    assert [r.raw for r in refs] == ["ICH M7", "M50"]
    res = resolve(refs[1], D, cat)
    assert (res.status, res.reason) == (S.UNRESOLVED, "continuation code not in catalog")
    # a primary reference far beyond the family is still verified_invalid
    assert resolve_text("ICH M50", D, cat).status is S.VERIFIED_INVALID


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        ("314.999", "fda_guidance"),
        ("E99", "fda_guidance"),
        ("S 30", "fda_guidance"),
        ("Q99", "fda_guidance"),
        ("21 CFR 314.999", "cfr"),
        ("§ 314.999", "cfr"),
        ("ICH Q99", "ich"),
        ("section 505(b)(2) of the FD&C Act", "statute"),
        ("Product Identifiers Under the Drug Supply Chain Security Act", "fda_guidance"),
    ],
)
def test_classify_needs_an_explicit_marker(cat: Catalogs, raw: str, kind: str) -> None:
    assert classify(raw) == kind
    if kind == "fda_guidance":
        assert resolve_text(raw, date(2024, 6, 1), cat).status is S.UNRESOLVED


def test_cfr_matching_is_case_insensitive() -> None:
    assert spans("21 cfr 314.50 and 21 CFR PART 314.110 and 21 Cfr 601") == [
        ("cfr", "21 cfr 314.50"),
        ("cfr", "21 CFR PART 314.110"),
        ("cfr", "21 Cfr 601"),
    ]


def test_year_in_unquoted_title_is_part_of_it(tmp_path: Path) -> None:
    cat = _committed_catalog(tmp_path)
    text = "see guidance for industry Questions and Answers on Juice HACCP Regulation (2003). Next"
    (ref,) = find_references(text)
    assert ref.raw.endswith("(2003)")
    res = resolve(ref, None, cat)
    assert res.status is S.RESOLVED
    assert "2003" in next(r for r in cat.guidance if r.guidance_id == res.targets[0]).title


def test_clipped_storage_copy_without_match_text_is_never_matched(cat: Catalogs) -> None:
    raw = ("Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products " * 2)[
        :120
    ]
    res = resolve(ref("fda_guidance", raw), D, cat)
    assert res.status is S.UNRESOLVED
    assert "clipped" in res.reason


# ---- CFR continuations: measurements and years are not citations ---------------------------


@pytest.mark.parametrize(
    "text",
    [
        "21 CFR 314.50 and 600.9 mL",
        "21 CFR 314.50, 12.5 mg",
        "21 CFR 314.50 and 50.5 mg",
    ],
)
def test_section_continuation_quantity_is_not_emitted(text: str, cat: Catalogs) -> None:
    got = resolve_all(text, date(2024, 1, 1), cat)
    assert [r.ref.raw for r in got] == ["21 CFR 314.50"]
    assert [r.status for r in got] == [S.RESOLVED]


@pytest.mark.parametrize(
    ("text", "first"),
    [
        ("21 CFR 314 and 2024", "21 CFR 314"),
        ("21 CFR 314 \u2013 2024", "21 CFR 314"),
        ("21 CFR 314 \u2014 25", "21 CFR 314"),
        ("21 CFR Part 11 and 12 months", "21 CFR Part 11"),
    ],
)
def test_part_continuation_year_dash_quantity_is_not_emitted(
    text: str, first: str, cat: Catalogs
) -> None:
    got = resolve_all(text, date(2024, 1, 1), cat)
    assert [r.ref.raw for r in got] == [first]
    assert not any(r.ref.continuation for r in got)


def test_continuation_follows_full_citation_status(cat: Catalogs) -> None:
    """A section-shaped continuation is judged like the same section cited in full (D-003)."""
    got = resolve_all("21 CFR 314.125, 314.999", date(2024, 1, 1), cat)
    assert [r.ref.raw for r in got] == ["21 CFR 314.125", "314.999"]
    assert [r.ref.continuation for r in got] == [False, True]
    assert got[1].status is S.VERIFIED_INVALID
    assert got[1].reason == "section absent from eCFR as of the given date"
    full = resolve_all("21 CFR 314.999", date(2024, 1, 1), cat)[0]
    assert (full.status, full.reason) == (got[1].status, got[1].reason)
    # a bare section after a full citation is kept, not dropped
    kept = resolve_all("21 CFR 314.50, 314.110", date(2024, 1, 1), cat)
    assert [(r.ref.raw, r.status) for r in kept] == [
        ("21 CFR 314.50", S.RESOLVED),
        ("314.110", S.RESOLVED),
    ]


def test_continuation_other_title_and_real_shape(cat: Catalogs) -> None:
    other = resolve_all("40 CFR parts 210 and 211", D, cat)
    assert [(r.ref.continuation, r.status, r.reason) for r in other] == [
        (False, S.UNRESOLVED, "title not covered"),
        (True, S.UNRESOLVED, "title not covered"),
    ]
    real = resolve_all("21 CFR 201.17 and 201.18", D, cat)
    assert [(r.ref.raw, r.ref.continuation, r.status) for r in real] == [
        ("21 CFR 201.17", False, S.RESOLVED),
        ("201.18", True, S.RESOLVED),
    ]
