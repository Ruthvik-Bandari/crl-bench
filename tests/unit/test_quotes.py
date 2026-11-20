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
    assert (m.tier, m.flags) == ("1", ())
    assert TEXT[m.start : m.end] == "Provide full reports"


def test_tier2_whitespace_maps_back_to_original_span() -> None:
    m = match_quote("stability data are insufficient to support", TEXT)
    assert m.tier == "2"
    assert TEXT[m.start : m.end] == "stability data\nare insufficient to support"
    assert m.verbatim


def test_tier3_ellipsis() -> None:
    m = match_quote("The (b) (4) stability data ... support the shelf life.", TEXT)
    assert (m.tier, m.flags) == ("3", ("ellipsis",))
    assert not m.verbatim


def test_tier2h_skips_page_furniture_and_maps_span() -> None:
    m = match_quote("are insufficient to support the shelf life. Provide full reports", TEXT)
    assert m.tier == "2h"
    assert m.verbatim
    assert "Reference ID: 4512345" in TEXT[m.start : m.end]  # header lines inside the span
    assert TEXT[m.start : m.end].startswith("are insufficient")
    assert TEXT[m.start : m.end].endswith("Provide full reports")


def test_tier2h_footnote_lines_and_wrapped_url() -> None:
    text = (
        "The sponsor must resubmit the data.\n"
        "1 https://www.fda.gov/media/12345/\ndownload-this-file-now\n"
        "Page 2 of 7\nU.S. Food and Drug Administration\nSilver Spring, MD 20993\nwww.fda.gov\n"
        "BLA 123456\n"
        "Then provide the full report within 30 days.\n"
    )
    m = match_quote(
        "The sponsor must resubmit the data. Then provide the full report within 30 days.", text
    )
    assert m.tier == "2h"
    assert not match_quote("The sponsor must resubmit the data. Something else.", text).verbatim


def test_tier3_header_stitch_when_header_is_inline() -> None:
    text = "Provide the stability data Page 3 of 7 for all lots tested."
    m = match_quote("Provide the stability data for all lots tested.", text)
    assert m.tier == "3"
    assert "header_stitch" in m.flags
    assert not m.verbatim


def test_near_verbatim_flags_ocr_repair_elision_and_punctuation() -> None:
    text = (
        "You did not provide adequate stabilty data to support the proposed shelf life for "
        "the drug product, including long term and accelerated studies at three lots."
    )
    ocr = match_quote(
        "You did not provide adequate stability data to support the proposed shelf life for "
        "the drug product, including long term and accelerated studies at three lots.",
        text,
    )
    assert (ocr.tier, ocr.flags) == ("3", ("ocr_repair",))
    elided = match_quote(
        "You did not provide adequate stabilty data to support the proposed shelf life for "
        "the drug product at three lots.",
        text,
    )
    assert (elided.tier, elided.flags) == ("3", ("elision",))
    punct = match_quote(
        "You did not provide adequate stabilty data, to support the proposed shelf life for "
        "the drug product - including long term and accelerated studies at three lots.",
        text,
    )
    assert (punct.tier, punct.flags) == ("3", ("punctuation",))
    far = match_quote(
        "Completely different words that never occur anywhere in this letter at all", text
    )
    assert far.tier == "0"


def test_ellipsis_in_the_letter_is_not_an_artifact() -> None:
    text = "Provide the data... then stop. Page 3 of 7 Continue here."
    # the letter has "..." here; the quote needs only the header repair
    m = match_quote("Provide the data... then stop. Continue here.", text)
    assert (m.tier, m.flags) == ("3", ("header_stitch",))
    # an ellipsis the letter lacks is still flagged
    skipped = match_quote("Provide the ... stop.", "Provide the data and then stop. Page 3")
    assert skipped.flags == ("ellipsis",)


def test_tier3_redaction_drop() -> None:
    m = match_quote("The stability data are insufficient to support", TEXT)
    assert (m.tier, m.flags) == ("3", ("redaction_drop",))


def test_tier3_escape_artifact() -> None:
    m = match_quote("1. Product quality.\\nThe (b) (4) stability data", TEXT)
    assert m.tier == "3"
    assert m.flags == ("escape_artifact",)


def test_no_match_reports_surface_flags() -> None:
    m = match_quote("Completely invented... deficiency text", TEXT)
    assert (m.tier, m.flags) == ("0", ("ellipsis",))
    assert match_quote("", TEXT).tier == "0"


def test_reference_id_furniture_without_a_colon() -> None:
    from crl_bench.evaluation.quotes import furniture_ranges

    assert furniture_ranges("text\nReference ID 1234567\n") == [(5, 26)]
    assert furniture_ranges("text\nReference ID: 1234567\n") == [(5, 27)]


def test_near_verbatim_tier3_carries_the_letter_span() -> None:
    text = (
        "Intro sentence here.\n"
        "The stability data submitted are insufficient to support the proposed shelf life of "
        "twenty-four months for the drug product.\nClosing words."
    )
    quote = text[text.index("The stability") :].replace("insufficient", "insuficient")
    quote = quote.split("\nClosing")[0]
    m = match_quote(quote, text)
    assert m.tier == "3"
    assert m.start is not None
    assert m.end is not None
    assert text[m.start : m.end].startswith("The stability")
    assert text[m.start : m.end].endswith("drug product")


def test_furniture_covers_the_bla_original_header() -> None:
    from crl_bench.evaluation.quotes import furniture_ranges

    text = "keep\nBLA 761427/Original 2\nNDA 123456\nkeep too\n"
    cut = [text[a:b].strip() for a, b in furniture_ranges(text)]
    assert cut == ["BLA 761427/Original 2", "NDA 123456"]
