from __future__ import annotations

from crl_bench.evaluation.quotes import match_quote

TEXT = (
    "1. Product quality.\n"
    "The (b) (4) stability data\nare insufficient to support the shelf life.\n"
    "Reference ID: 4512345\n"
    "Provide full reports for all lots.\n"
)


def test_tier1_exact_span() -> None:
    m = match_quote("Provide full reports", TEXT)
    assert (m.tier, m.flags) == (1, ())
    assert TEXT[m.start : m.end] == "Provide full reports"


def test_tier2_whitespace_maps_back_to_original_span() -> None:
    m = match_quote("stability data are insufficient to support", TEXT)
    assert m.tier == 2
    assert TEXT[m.start : m.end] == "stability data\nare insufficient to support"
    assert m.verbatim


def test_tier3_ellipsis() -> None:
    m = match_quote("The (b) (4) stability data ... support the shelf life.", TEXT)
    assert (m.tier, m.flags) == (3, ("ellipsis",))
    assert not m.verbatim


def test_tier3_header_stitch_when_header_omitted() -> None:
    m = match_quote("are insufficient to support the shelf life. Provide full reports", TEXT)
    assert m.tier == 3
    assert "header_stitch" in m.flags


def test_tier3_redaction_drop() -> None:
    m = match_quote("The stability data are insufficient to support", TEXT)
    assert (m.tier, m.flags) == (3, ("redaction_drop",))


def test_tier3_escape_artifact() -> None:
    m = match_quote("1. Product quality.\\nThe (b) (4) stability data", TEXT)
    assert m.tier == 3
    assert m.flags == ("escape_artifact",)


def test_no_match_reports_surface_flags() -> None:
    m = match_quote("Completely invented... deficiency text", TEXT)
    assert (m.tier, m.flags) == (0, ("ellipsis",))
    assert match_quote("", TEXT).tier == 0
