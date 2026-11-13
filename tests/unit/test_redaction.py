from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from crl_bench.extract.redaction import MARKER_RE, find_redactions, is_fully_redacted


@pytest.mark.parametrize(
    "text",
    [
        "under 505(b)(2) pathway",
        "under 505 (b)(2) pathway",
        "see 351(a) and 351(b)(2)",
        "per 314.50(b)(4) requirements",
        "see § 601.2(b)(1) for details",
        "chain 314.50(d)(b)(1) here",
        "section 3A(b)(4) here",
        "3A(b)(4)",
        "21 CFR 314.125 (b)(2)",
        "505 (b)(2)",
        "505(b)(2)",
        "section 505 (b)(2)",
        "§ 601.2(b)(1)",
        "see 351 (b)(4)",
    ],
)
def test_statute_references_are_not_redactions(text: str) -> None:
    assert find_redactions(text) == []


@pytest.mark.parametrize(
    ("marker", "exemption"),
    [
        ("(b) (4)", "b4"),
        ("(b)(4)", "b4"),
        ("( b ) ( 4 )", "b4"),
        ("(D) (4)", "b4"),
        ("(6) (4)", "b4"),
        ("(B)(5)", "b5"),
        ("(h)(9)", "b9"),
        ("(b)(6)", "b6"),
        ("(b)(7)(C)", "b7C"),
        ("(b) (7) (C)", "b7C"),
        ("(b)(7)(F)", "b7F"),
    ],
)
def test_markers_detected_with_exact_offsets(marker: str, exemption: str) -> None:
    text = f"Your {marker} facility, and {marker}."
    first = text.index(marker)
    second = text.rindex(marker)
    got = find_redactions(text)
    assert [(r.span.start, r.span.end, r.exemption, r.raw) for r in got] == [
        (first, first + len(marker), exemption, marker),
        (second, second + len(marker), exemption, marker),
    ]


def test_ordinary_words_and_punctuation_before_marker_do_not_exclude() -> None:
    for prefix in ("your ", "at ", "the ", ", ", ": ", "", "\n"):
        assert len(find_redactions(f"{prefix}(b)(4)")) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Original 1\n(b) (4)",
        "applicable 7\n(b)(4)",
        "STN 125713 (b)(4)",
        "14 (b)(4)",
        "(dated )))(6)(4)",
        "your (b) (4) facility",
        "at\n\n(b)(4)",
    ],
)
def test_true_redactions_are_not_statutes(text: str) -> None:
    assert len(find_redactions(text)) == 1


def test_two_spaces_before_marker_breaks_statute_attachment() -> None:
    assert len(find_redactions("section 505  (b)(4)")) == 1


@given(st.text(alphabet="()bD450h6C7 \nxyz§.", max_size=80))
def test_spans_match_raw_sorted_non_overlapping(text: str) -> None:
    last_end = 0
    for r in find_redactions(text):
        assert text[r.span.start : r.span.end] == r.raw
        assert r.span.start >= last_end
        last_end = r.span.end


def test_property_alphabet_actually_finds_markers() -> None:
    assert find_redactions("x\n(b) (4)\n(D)(5)")


def test_fully_redacted_page() -> None:
    assert is_fully_redacted("Page 5 — STN 125713 — Dr. X\n(b) (4)\n")


def test_not_fully_redacted_with_real_paragraph() -> None:
    text = (
        "We have completed our review and have the following comments about "
        "your (b) (4) facility and its inspection history."
    )
    assert not is_fully_redacted(text)


def test_not_fully_redacted_without_marker() -> None:
    assert not is_fully_redacted("Page 5 — STN 125713 — Dr. X\n\n")
    assert not is_fully_redacted("")


@pytest.mark.parametrize(
    "text",
    [
        "Reference ID: 5359825(b) (4)",
        "Reference ID: 4573859 46 971 (b) (4)",
        "reference id 5359825 (b)(4)",
        "Reference ID: 5359825\n(b) (4)",
        "ID 4573859 46 971 (b) (4)",
        "x 12345(b)(4)",
    ],
)
def test_footer_glued_to_marker_run_is_a_redaction(text: str) -> None:
    assert len(find_redactions(text)) == 1


@pytest.mark.parametrize(
    "text",
    ["505(b)(2)", "314.50(b)(4)", "3A(b)(4)", "section 505 (b)(2)", "1234(b)(4)", "505 (b)(4)"],
)
def test_real_statute_shapes_stay_suppressed(text: str) -> None:
    assert find_redactions(text) == []


def test_only_exemption_7_takes_a_subpart_and_not_across_a_newline() -> None:
    got = find_redactions("(b) (4)\n(A) Provide the data")
    assert [(r.exemption, r.raw) for r in got] == [("b4", "(b) (4)")]
    got = find_redactions("(b)(4) (A) here")
    assert [(r.exemption, r.raw) for r in got] == [("b4", "(b)(4)")]
    got = find_redactions("(b)(7)\n(C) next")
    assert [(r.exemption, r.raw) for r in got] == [("b7", "(b)(7)")]
    got = find_redactions("(b) (7) \t(C) here")
    assert [(r.exemption, r.raw) for r in got] == [("b7C", "(b) (7) \t(C)")]


def test_marker_regex_is_exported() -> None:
    assert MARKER_RE.search("a (b)(4) b")


@pytest.mark.parametrize(
    "text", ["(6)\n\n(7)", "(6)\n(7)", "(D)\n(4)", "(b)\n\n(4)", "(b) (\n4)", "(b\n) (4)"]
)
def test_marker_does_not_span_a_blank_line_or_wrap_an_ocr_variant(text: str) -> None:
    assert find_redactions(text) == []
    assert MARKER_RE.search(text) is None


@pytest.mark.parametrize("text", ["(b) \n(4)", "(b)\n(4)", "(B)\n  (4)"])
def test_a_literal_b_marker_wrapped_onto_the_next_line_is_kept(text: str) -> None:
    """A PDF stamp broken by layout ("(b) \n(4)", 39 in the real canonical text) is a redaction."""
    got = find_redactions(f"Reference ID: 4241941\n{text}\n\nBLA 1")
    assert [(r.exemption, r.raw) for r in got] == [("b4", text)]


def test_marker_keeps_ocr_tolerant_spacing_within_a_line() -> None:
    got = find_redactions("x ( b ) ( 4 ) y")
    assert [r.exemption for r in got] == ["b4"]


@pytest.mark.parametrize("space", [chr(0xA0), chr(0x2009), chr(0x202F)])
def test_unicode_spaces_inside_a_marker_are_matched(space: str) -> None:
    assert [r.exemption for r in find_redactions(f"(b){space}(4)")] == ["b4"]
    assert [r.exemption for r in find_redactions(f"({space}b{space}){space}({space}7{space})")] == [
        "b7"
    ]


def test_unicode_space_does_not_cross_a_newline() -> None:
    assert find_redactions("(6)\n\n(7)") == []


@pytest.mark.xfail(strict=True, reason="D-013 note 2026-11-13: wrapped statute cites are counted")
@pytest.mark.parametrize("text", ["21 CFR 314.125\n(b)(2) applies", "section 505\n(b)(2)"])
def test_wrapped_statute_cite_is_not_a_redaction(text: str) -> None:
    assert find_redactions(text) == []
