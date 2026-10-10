"""T1 matcher: span IoU with a symmetric length bound, one-to-one, furniture-blind (E4)."""

from __future__ import annotations

from crl_bench.evaluation.t1 import t1_match
from crl_bench.schemas import Category, CharSpan, GoldDeficiency

D1 = (
    "1. The stability data submitted are insufficient to support the proposed shelf life of "
    "twenty-four months for the drug product."
)
D2 = (
    "2. The facility inspection identified significant objectionable conditions in the "
    "aseptic filling area that must be corrected."
)
D3 = (
    "3. You did not provide a validated analytical method for release testing of the drug "
    "substance impurity profile."
)
FURNITURE = "Reference ID: 4512345\nBLA 761234\nPage 2\n"
INTRO = "Dear Sponsor,\n\nWe have reviewed your application and cannot approve it.\n\n"
LETTER = f"{INTRO}{D1}\n\n{D2}\n\n{FURNITURE}\n{D3}\n\nSincerely,\nFDA\n"


def _gold(text: str, letter: str = LETTER) -> GoldDeficiency:
    start = letter.index(text)
    return GoldDeficiency(
        span=CharSpan(start=start, end=start + len(text)),
        quote=text,
        primary_category=Category.PRODUCT_QUALITY,
    )


def _span_gold(first: str, last: str) -> GoldDeficiency:
    start = LETTER.index(first)
    end = LETTER.index(last) + len(last)
    return GoldDeficiency(
        span=CharSpan(start=start, end=end),
        quote=LETTER[start:end],
        primary_category=Category.PRODUCT_QUALITY,
    )


def test_perfect_match() -> None:
    res = t1_match([_gold(D1), _gold(D2), _gold(D3)], [D1, D2, D3], LETTER)
    assert (res.precision, res.recall, res.f1) == (1.0, 1.0, 1.0)
    assert [(m.gold_idx, m.pred_idx, m.tier) for m in res.matched] == [
        (0, 0, "1"),
        (1, 1, "1"),
        (2, 2, "1"),
    ]
    assert res.unmatched_gold == []
    assert res.unmatched_pred == []


def test_whole_letter_exploit_fails() -> None:
    gold = [_gold(D1), _gold(D2), _gold(D3)]
    res = t1_match(gold, [LETTER.strip()], LETTER)
    assert res.matched == []
    assert res.recall == 0.0
    assert res.precision == 0.0
    assert res.unmatched_pred == [0]


def test_short_fragment_exploit_fails() -> None:
    gold = [_gold(D1)]
    res = t1_match(gold, ["insufficient to support"], LETTER)  # contained in gold, but tiny
    assert res.matched == []
    assert res.unmatched_gold == [0]
    assert res.unmatched_pred == [0]
    # a fragment just above gold/3 and with IoU < 0.5 still fails on IoU
    res = t1_match(gold, [D1[: len(D1) // 2 - 5]], LETTER)
    assert res.matched == []


def test_length_bound_is_symmetric_even_when_iou_would_pass() -> None:
    # prediction is 2.9x gold: bound passes but IoU is ~0.34, so it fails; with a contained gold
    # that is >3x shorter the bound is what rejects the pair
    gold = [_gold("The facility inspection identified")]
    res = t1_match(gold, [D2], LETTER)
    assert res.matched == []


def test_page_break_spanning_gold_with_furniture() -> None:
    gold = [_span_gold("2. The facility", "that must be corrected.")]
    gold_span = gold[0].span
    # the gold is D2 only; make a gold that spans the page break and a prediction that omits it
    brk = _span_gold("2. The facility", "Page 2")
    assert LETTER[brk.span.start : brk.span.end].endswith(FURNITURE.strip())
    res = t1_match([brk], [D2], LETTER)
    assert len(res.matched) == 1
    assert res.matched[0].iou > 0.95  # furniture removed from gold
    assert gold_span.end < brk.span.end
    # a prediction quoted with the furniture inside is tier 2h and still matches
    both = "Page 2\n\n" + D3
    tail = _span_gold("Page 2", D3[-20:])
    res = t1_match([tail], [both], LETTER)
    assert res.matched
    assert res.matched[0].tier in ("1", "2", "2h")
    assert res.recall == 1.0


def test_prediction_with_furniture_inside_matches_clean_gold() -> None:
    quote = f"{D2}\n\n{FURNITURE}\n{D3}"
    gold = [_span_gold(D2, D3[-10:])]
    res = t1_match(gold, [quote], LETTER)
    assert len(res.matched) == 1
    assert res.matched[0].tier == "1"
    assert res.matched[0].iou == 1.0


def test_many_to_one_contention_is_one_to_one() -> None:
    gold = [_gold(D1)]
    near = D1[:-8]  # slightly shorter, IoU < 1
    res = t1_match(gold, [near, D1, D1], LETTER)
    assert len(res.matched) == 1
    assert res.matched[0].pred_idx == 1  # best IoU wins, ties go to the lower index
    assert res.unmatched_pred == [0, 2]
    assert res.precision == 1 / 3
    assert res.recall == 1.0


def test_one_prediction_cannot_cover_two_gold_items() -> None:
    gold = [_gold(D1), _gold(D2)]
    merged = _span_gold(D1, D2[-15:])
    res = t1_match(gold, [LETTER[merged.span.start : merged.span.end]], LETTER)
    assert res.matched == []  # merged items are not credited


def test_unlocatable_prediction_is_false_positive() -> None:
    res = t1_match(
        [_gold(D1)], [D1, "This sentence is not in the letter at all, anywhere."], LETTER
    )
    assert res.unmatched_pred == [1]
    assert res.pred_tiers == ["1", "0"]
    assert res.precision == 0.5
    assert res.recall == 1.0


def test_tier3_match_counts_but_is_flagged() -> None:
    both = f"{D1}\n\n{D2}"
    altered = both.replace("significant", "signifcant")  # one OCR-style repair in ~38 tokens
    res = t1_match([_gold(both)], [altered], LETTER)
    assert len(res.matched) == 1
    pair = res.matched[0]
    assert pair.tier == "3"
    assert "ocr_repair" in pair.flags
    assert res.tier3_matches == [pair]
    assert pair.iou >= 0.9
    assert res.recall == 1.0


def test_accepts_objects_with_quote_and_empty_cases() -> None:
    class Q:
        quote = D1

    assert t1_match([_gold(D1)], [Q()], LETTER).f1 == 1.0
    assert t1_match([], [], LETTER).f1 == 1.0
    none = t1_match([_gold(D1)], [], LETTER)
    assert (none.precision, none.recall, none.f1) == (0.0, 0.0, 0.0)
    extra = t1_match([], [D1], LETTER)
    assert extra.precision == 0.0
    assert extra.unmatched_pred == [0]
