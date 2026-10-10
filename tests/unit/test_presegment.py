"""The pre-segmenter proposes spans from numbered items and discipline headings (synthetic text)."""

from itertools import pairwise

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
    ps = presegment(LETTER)
    head = [p for p in ps if p.kind == "heading"]
    assert len(head) == 1
    assert head[0].heading == "NONCLINICAL"
    assert LETTER[head[0].start : head[0].end].startswith("The nonclinical package")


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
