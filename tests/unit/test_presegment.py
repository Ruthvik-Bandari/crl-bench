"""The pre-segmenter proposes spans from numbered items and discipline headings (synthetic text)."""

import json
from itertools import pairwise
from pathlib import Path

import pytest

from crl_bench.annotation.presegment import furniture_spans, presegment

LETTER = (
    "Dear Sponsor:\n\nCOMPLETE RESPONSE\n\n"
    "1. Not a deficiency: standard opening language.\n\n"
    "PRODUCT QUALITY\n\n"
    "1. Your stability data do not support the shelf life. a. Submit data.\n"
    "b. Justify the criterion.\n"
    "Reference ID: 1234567\n"
    "Page 2 \u2013 STN BL 125734/0 \u2013 Name\n"
    "(1) a sub-item that is not an item\n"
    "2. The carton omits the storage statement. Revise the carton.\n"
    "Reference ID: 1234567\n\n"
    "FACILITY INSPECTIONS\n\n"
    "3. A recent inspection found cGMP problems at your site.\n\n"
    "NONCLINICAL\n\n"
    "The nonclinical package has no study of the new impurity, so a qualification is needed.\n\n"
    "SAFETY UPDATE\n\n"
    "1. Describe in detail any significant changes.\n"
    "2. Present a retabulation.\n\n"
    "Within one year after the date of this letter, you are required to resubmit.\n"
    "Sincerely,\n"
)


def spans(text: str) -> list[str]:
    return [text[p.start : p.end] for p in presegment(text)]


def test_numbered_items_start_at_number_and_exclude_headings() -> None:
    got = spans(LETTER)
    nums = [s for s in got if s[0].isdigit()]
    assert [s[:2] for s in nums] == ["1.", "2.", "3."]
    assert not any("PRODUCT QUALITY" in s or "FACILITY INSPECTIONS" in s for s in got)
    assert not any(s.startswith("(1)") for s in got)  # sub-item style is not the dominant one


def test_offsets_are_exact_and_non_overlapping() -> None:
    ps = presegment(LETTER)
    assert all(LETTER[p.start : p.end] == LETTER[p.start : p.end].strip() for p in ps)
    assert all(a.end <= b.start for a, b in pairwise(ps))
    assert [p.number for p in ps if p.kind == "numbered"] == [1, 2, 3]


def test_page_furniture_stays_in_the_middle_but_never_ends_a_span() -> None:
    first = spans(LETTER)[0]
    assert "Reference ID: 1234567" in first
    assert first.endswith("(1) a sub-item that is not an item")
    second = spans(LETTER)[1]
    assert second.endswith("Revise the carton.")  # trailing Reference ID trimmed
    for p in presegment(LETTER):
        last = p.end - 1
        assert not any(a <= last < b for a, b in furniture_spans(LETTER))


def test_unnumbered_discipline_section_is_proposed_from_its_body() -> None:
    ps = presegment(LETTER, headings=True)
    head = [p for p in ps if p.kind == "heading"]
    assert len(head) == 1
    assert head[0].heading == "NONCLINICAL"
    assert LETTER[head[0].start : head[0].end].startswith("The nonclinical package")


def test_heading_proposals_are_off_by_default() -> None:
    assert not [p for p in presegment(LETTER) if p.kind == "heading"]


def test_additional_comments_section_is_not_proposed_e9() -> None:
    t = "PRODUCT QUALITY\n\n1. Real deficiency text here.\n\nADDITIONAL COMMENTS\n\n2. A comment.\n"
    assert [s[:2] for s in spans(t)] == ["1."]


def test_title_case_sub_heading_is_a_stop_and_wrapped_fragment_is_not() -> None:
    t = "1. First item text.\n\nReference Standards\n\nbody\n2. Second item.\n"
    assert spans(t)[0] == "1. First item text."
    t = "1. The result of the Drug\nSubstance Study\nwas poor.\n2. Next.\n"
    assert spans(t)[0].endswith("was poor.")


def test_reservation_with_parenthesized_number_and_labeling_sections() -> None:
    assert presegment("(1) We reserve comment on the proposed labeling.\n") == []
    t = "PRESCRIBING INFORMATION\n\n1. Revise the highlights section as shown.\n"
    assert len(presegment(t)) == 1


def test_embedded_discipline_word_is_not_a_heading() -> None:
    t = "1. The study of\nSafety\nwas not adequate.\n2. Next.\n"
    assert spans(t)[0].endswith("was not adequate.")


def test_reference_id_without_colon_is_furniture() -> None:
    t = "1. Item text.\nReference ID 1234567\n"
    assert spans(t) == ["1. Item text."]


def test_boilerplate_sections_and_closing_are_not_proposed() -> None:
    got = " ".join(spans(LETTER))
    assert "Describe in detail" not in got
    assert "Within one year" not in got
    assert "standard opening language" not in got


def test_reservation_item_and_text_without_items_give_nothing() -> None:
    assert presegment("Dear Sponsor:\n\nWe have reviewed your application.\n") == []
    t = "LABELING\n\n1. We reserve comment on the proposed labeling until we are ready.\n"
    assert presegment(t) == []


def test_paren_and_close_paren_numbering_and_gaps() -> None:
    t = "CLINICAL\n(1) First finding here.\n(2) Second finding.\n(5) Fifth finding.\n"
    assert [s[:3] for s in spans(t)] == ["(1)", "(2)", "(5)"]
    t = "1) First.\n2) Second.\n(301) 796-5964 is a phone number.\n"
    assert [s[:2] for s in spans(t)] == ["1)", "2)"]


def test_never_crashes_on_odd_text() -> None:
    for t in ("", "\n\n", "1.", "1. ", "(b) (4)\n(b) (4)\n", "CLINICAL"):
        presegment(t)


def test_heading_before_a_numbered_item_is_never_demoted() -> None:
    # nda207987 shape: intro text, then the heading with no blank lines, then item 1.
    t = (
        "We describe our reasons for this action below.  \nCLINICAL \n"
        "1.\t Because the effect is usually manifest rapidly, we feel confident.\n"
        "2. A second finding about the trial.\n"
    )
    assert [s[:2] for s in spans(t)] == ["1.", "2."]
    # nda201848 shape: mixed-case heading with a trailing space.
    t = "reasons for this action below.\nClinical \n1. The NDA lacks data.\n2. More data.\n"
    assert [s[:2] for s in spans(t)] == ["1.", "2."]
    # bla761192 shape: discipline heading, then a title-case sub-heading, then the item.
    t = (
        "recommendations to address these issues.\nPRODUCT QUALITY\nBotanical Raw Material\n"
        "1. Authentication is solely based on morphology.\n2. Another point.\n"
    )
    assert [s[:2] for s in spans(t)] == ["1.", "2."]


def test_hyphenated_title_case_sub_headings_are_stops() -> None:
    for head in ("In-House Reference Standards", "Post-Approval Stability Protocol"):
        t = f"1. First item text.\n\n{head}\n\nbody\n2. Second item.\n"
        assert spans(t)[0] == "1. First item text."


def test_ocr_furniture_without_spaces_is_trimmed() -> None:
    t = "1. Item text.\nNDA207987 \nPage3\n"
    assert spans(t) == ["1. Item text."]


def test_numbered_proposals_over_the_real_letters_do_not_regress() -> None:
    path = Path(__file__).resolve().parents[2] / "data/interim/letters/2026-10-05/extracted.jsonl"
    if not path.is_file():
        pytest.skip("data/interim is not available")
    total = 0
    for line in path.read_text("utf-8").splitlines():
        total += len(presegment(json.loads(line)["text"]))
    assert total >= 1200  # 989 after the round-1 regression, 1271, then 1399 with letterhead fix


def test_letterhead_complete_response_closes_at_the_first_numbered_item() -> None:
    # Title before the salutation, first deficiency has no discipline heading (nda209529-shaped).
    t = (
        "NDA 209529\nCOMPLETE RESPONSE\nAcme Pharma\nDear Ms. Smith:\n"
        "We cannot approve this application in its present form.\nDeficiencies:\n"
        "1. During a recent inspection our investigator observed objectionable conditions.\n"
        "2. The drug substance is not adequately controlled.\n\n"
        "SAFETY UPDATE\n\n1. Describe any significant changes.\n"
    )
    assert [s[:2] for s in spans(t)] == ["1.", "2."]
    assert not any("Describe any significant" in s for s in spans(t))  # body sections still skip


def test_without_a_salutation_a_body_complete_response_section_stays_excluded() -> None:
    # No "Dear" line: the heading must not be mistaken for the letterhead title.
    t = (
        "We have reviewed your application.\n\nCOMPLETE RESPONSE\n\n"
        "1. Not a deficiency: standard opening language.\n\n"
        "PRODUCT QUALITY\n\n2. The shelf life is not supported by the stability data.\n"
    )
    assert [s[:2] for s in spans(t)] == ["2."]
