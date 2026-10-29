"""Inter-annotator agreement: matching, kappa (hand-computed), bootstrap, and the report.

Every expected number is worked out by hand in the comments; kappa is also re-derived with an
independent count formulation (``n * sum(diag) - sum(row * col)`` over ``n^2 - sum(row * col)``)
that shares no code with ``cohen_kappa``.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.evaluation.agreement import (
    AgreementError,
    cluster_bootstrap,
    cohen_kappa,
    compute_agreement,
    iou,
    match_spans,
    milestone,
    percentile,
    render_agreement_report,
    resample_families,
)
from crl_bench.schemas import CharSpan, GoldDeficiency, GoldLetter, GoldReference

SHA = "a" * 64
PQ, LAB, NC = "product_quality", "labeling", "nonclinical"


def sp(start: int, end: int) -> CharSpan:
    return CharSpan(start=start, end=end)


def dfn(
    start: int = 0,
    end: int = 50,
    cat: str = PQ,
    *,
    unreadable: bool = False,
    refs: Sequence[GoldReference] = (),
    asks: Sequence[tuple[int, int]] = (),
) -> GoldDeficiency:
    return GoldDeficiency.model_validate(
        {
            "span": {"start": start, "end": end},
            "quote": "SECRETQUOTE",
            "primary_category": cat,
            "unreadable": unreadable,
            "references": [r.model_dump() for r in refs],
            "fda_requests": [
                {"span": {"start": a, "end": b}, "quote": "SECRETASK"} for a, b in asks
            ],
        }
    )


def ref(
    target: str,
    *,
    origin: str = "prediction_accepted",
    source: str = "named_in_letter",
    status: str = "resolved",
) -> GoldReference:
    return GoldReference.model_validate(
        {
            "text": target,
            "source": source,
            "origin": origin,
            "status": status,
            "targets": [target] if status == "resolved" else [],
        }
    )


def letter(
    lid: str, who: str, defs: Sequence[GoldDeficiency], *, abstain: str | None = None
) -> GoldLetter:
    return GoldLetter(
        letter_id=lid,
        text_sha256=SHA,
        annotator=who,  # type: ignore[arg-type]
        deficiencies=list(defs),
        abstain_note=abstain,
    )


def label_letters(
    pairs: Sequence[tuple[str, str]], *, family_size: int = 1, per_letter: int = 5
) -> tuple[list[GoldLetter], list[GoldLetter], dict[str, str]]:
    """Gold letters whose matched deficiencies carry exactly the given (A1, A2) labels."""
    a1: list[GoldLetter] = []
    a2: list[GoldLetter] = []
    fam: dict[str, str] = {}
    for n, start in enumerate(range(0, len(pairs), per_letter)):
        chunk = pairs[start : start + per_letter]
        lid = f"L{n:03d}"
        a1.append(
            letter(lid, "A1", [dfn(100 * i, 100 * i + 50, x) for i, (x, _) in enumerate(chunk)])
        )
        a2.append(
            letter(lid, "A2", [dfn(100 * i, 100 * i + 50, y) for i, (_, y) in enumerate(chunk)])
        )
        fam[lid] = f"F{n // family_size:03d}"
    return a1, a2, fam


def matrix_pairs(cats: Sequence[str], m: Sequence[Sequence[int]]) -> list[tuple[str, str]]:
    return [
        (cats[i], cats[j]) for i, row in enumerate(m) for j, c in enumerate(row) for _ in range(c)
    ]


def independent_kappa(m: Sequence[Sequence[int]]) -> float:
    n = sum(map(sum, m))
    diag = sum(m[i][i] for i in range(len(m)))
    rc = sum(sum(m[i]) * sum(row[i] for row in m) for i in range(len(m)))
    return (n * diag - rc) / (n * n - rc)


# --- matching ------------------------------------------------------------------------------


def test_iou_is_exact_on_half_open_spans() -> None:
    assert iou(sp(0, 100), sp(0, 50)) == Fraction(1, 2)
    assert iou(sp(0, 100), sp(100, 200)) == 0  # touching, no overlap
    assert iou(sp(5, 5), sp(5, 5)) == 0  # empty spans never match


def test_nested_span_matches_only_when_it_covers_half() -> None:
    assert match_spans([sp(0, 100)], [sp(20, 80)]) == [(0, 0, Fraction(3, 5))]  # 60/100
    assert match_spans([sp(0, 100)], [sp(0, 50)]) == [(0, 0, Fraction(1, 2))]  # exactly 0.5 counts
    assert match_spans([sp(0, 100)], [sp(0, 49)]) == []  # 0.49


def test_partial_overlap_below_half_does_not_match() -> None:
    assert match_spans([sp(0, 100)], [sp(60, 160)]) == []  # 40/160 = 0.25
    assert match_spans([sp(0, 100)], [sp(50, 150)]) == []  # 50/150 = 0.33
    assert match_spans([sp(0, 100)], [sp(40, 140)]) == []  # 60/140 = 0.43
    assert match_spans([sp(0, 100)], [sp(25, 125)]) == [(0, 0, Fraction(3, 5))]  # 75/125


def test_many_to_one_is_resolved_one_to_one_by_iou_then_earlier_start() -> None:
    # One A1 span, two A2 candidates with equal IoU 0.6: the earlier-starting one wins.
    assert match_spans([sp(0, 100)], [sp(40, 100), sp(0, 60)]) == [(0, 1, Fraction(3, 5))]
    # Mirror: two A1 spans compete for one A2 span; earlier A1 start wins.
    assert match_spans([sp(40, 100), sp(0, 60)], [sp(0, 100)]) == [(1, 0, Fraction(3, 5))]
    # A better IoU beats an earlier start.
    got = match_spans([sp(0, 100)], [sp(0, 60), sp(10, 100)])
    assert got == [(0, 1, Fraction(9, 10))]
    # Greedy, not optimal: A1[0] takes B[0] (0.9) and A1[1] is left unmatched.
    assert match_spans([sp(0, 100), sp(0, 70)], [sp(0, 90)]) == [(0, 0, Fraction(9, 10))]


def test_matching_is_one_to_one_everywhere() -> None:
    rng = random.Random(1)  # noqa: S311
    for _ in range(200):
        a = [sp(s := rng.randrange(0, 300), s + rng.randrange(1, 120)) for _ in range(6)]
        b = [sp(s := rng.randrange(0, 300), s + rng.randrange(1, 120)) for _ in range(6)]
        got = match_spans(a, b)
        assert len({i for i, _, _ in got}) == len(got) == len({j for _, j, _ in got})
        assert all(v >= Fraction(1, 2) for _, _, v in got)


# --- kappa ---------------------------------------------------------------------------------


def test_textbook_two_by_two_kappa() -> None:
    # 50 proposals: both yes 20, A yes/B no 5, A no/B yes 10, both no 15.
    # po = 35/50 = 0.7; pe = (25*30 + 25*20)/2500 = 0.5; kappa = 0.2/0.5 = 0.4.
    m = [[20, 5], [10, 15]]
    k = cohen_kappa(matrix_pairs([PQ, LAB], m))
    assert k.n == 50
    assert k.raw_agreement == pytest.approx(0.7)
    assert k.expected == pytest.approx(0.5)
    assert k.kappa == pytest.approx(0.4)
    assert k.kappa == pytest.approx(independent_kappa(m))


def test_three_category_kappa() -> None:
    # Rows A1, columns A2. Row sums 13, 17, 10; column sums 14, 17, 9; n = 40.
    # po = 28/40 = 0.7; pe = (13*14 + 17*17 + 10*9)/1600 = 561/1600 = 0.350625.
    # kappa = 0.349375/0.649375 = 0.538017...
    m = [[10, 2, 1], [3, 12, 2], [1, 3, 6]]
    k = cohen_kappa(matrix_pairs([PQ, LAB, NC], m))
    assert k.raw_agreement == pytest.approx(0.7)
    assert k.expected == pytest.approx(0.350625)
    assert k.kappa == pytest.approx(0.5380173, abs=1e-6)
    assert k.kappa == pytest.approx(independent_kappa(m))


def test_perfect_and_chance_level_kappa() -> None:
    assert cohen_kappa([(PQ, PQ), (LAB, LAB)]).kappa == pytest.approx(1.0)
    # Systematic disagreement: po = 0, pe = 0.5, kappa = -1.
    assert cohen_kappa([(PQ, LAB), (LAB, PQ)]).kappa == pytest.approx(-1.0)


def test_degenerate_kappa_is_undefined_not_zero_or_nan() -> None:
    single = cohen_kappa([(PQ, PQ)] * 5)  # one category, po = 1, pe = 1
    assert single.kappa is None
    assert single.reason is not None
    assert single.raw_agreement == 1.0
    assert cohen_kappa([(PQ, LAB)]).kappa is None  # n = 1
    assert cohen_kappa([(PQ, PQ)]).kappa is None  # n = 1
    empty = cohen_kappa([])
    assert (empty.kappa, empty.raw_agreement, empty.n) == (None, None, 0)
    # One rater constant, the other varied: kappa is DEFINED and is exactly 0.
    constant = cohen_kappa([(PQ, PQ), (PQ, PQ), (PQ, LAB), (PQ, LAB)])
    assert constant.kappa == 0.0


def test_degenerate_single_category_end_to_end() -> None:
    a1, a2, fam = label_letters([(PQ, PQ)] * 6)
    res = compute_agreement(a1, a2, fam, n_resamples=50)
    cl = res.classification
    assert cl.kappa.kappa is None
    assert (cl.ci.lo, cl.ci.hi, cl.ci.n_defined) == (None, None, 0)
    text = render_agreement_report(res, round_name="pilot", sha_a1=SHA, sha_a2=SHA)
    assert "Cohen's kappa: undefined (a single category" in text
    assert "M1 (pilot, kappa >= 0.5): **FAIL (kappa undefined)**" in text
    assert "nan" not in text.lower().replace("finan", "")


def test_milestone_thresholds() -> None:
    assert milestone(0.5, 0.5) == "PASS"
    assert milestone(0.4999, 0.5) == "FAIL"
    assert milestone(None, 0.6) == "FAIL (kappa undefined)"


def test_milestone_exactly_at_threshold_passes_despite_float_noise() -> None:
    assert milestone(0.5999999999999999, 0.6) == "PASS"
    assert milestone(0.6, 0.6) == "PASS"
    assert milestone(0.4999999999999999, 0.5) == "PASS"
    assert milestone(0.5996, 0.6) == "FAIL"


# --- bootstrap -----------------------------------------------------------------------------


def test_percentile_is_linear_interpolation() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(101)), 2.5) == 2.5
    assert percentile(list(range(101)), 97.5) == 97.5
    assert percentile([7.0], 2.5) == 7.0


def test_bootstrap_is_deterministic_for_a_fixed_seed() -> None:
    m = [[10, 2, 1], [3, 12, 2], [1, 3, 6]]
    a1, a2, fam = label_letters(matrix_pairs([PQ, LAB, NC], m), per_letter=2)
    first = compute_agreement(a1, a2, fam, n_resamples=300, seed=7).classification.ci
    again = compute_agreement(a1, a2, fam, n_resamples=300, seed=7).classification.ci
    other = compute_agreement(a1, a2, fam, n_resamples=300, seed=8).classification.ci
    assert first == again
    assert first.lo is not None
    assert first.hi is not None
    assert first.lo < 0.538 < first.hi
    assert other != first
    assert first.n_resamples == 300


def test_default_bootstrap_is_2000_resamples_with_a_fixed_seed() -> None:
    a1, a2, fam = label_letters([(PQ, PQ), (LAB, LAB), (PQ, LAB), (LAB, PQ)] * 3, per_letter=2)
    res = compute_agreement(a1, a2, fam)
    assert res.n_resamples == 2000
    assert res.seed == 20261010
    assert res.classification.ci.n_resamples == 2000


def test_families_are_resampled_whole() -> None:
    clusters = {
        "F1": ["L1", "L1", "L2"],  # two letters of one family travel together
        "F2": ["L3"],
        "F3": [],  # a family with no data is still a draw
        "F4": ["L4", "L5"],
    }
    seen: list[Counter[str]] = []

    def stat(items: list[str]) -> float | None:
        seen.append(Counter(items))
        return 0.0

    cluster_bootstrap(clusters, stat, n_resamples=200, seed=3)
    assert len(seen) == 200
    for c in seen:
        assert c["L1"] == 2 * c["L2"]  # L1 appears twice per L2, always together
        assert c["L4"] == c["L5"]
    assert any(c["L1"] > 2 for c in seen)  # a family can be drawn more than once
    assert any(c["L1"] == 0 for c in seen)  # or not at all


def test_resample_draws_with_replacement_from_family_keys() -> None:
    rng = random.Random(0)  # noqa: S311
    draws = [resample_families(["a", "b", "c"], rng) for _ in range(50)]
    assert all(len(d) == 3 for d in draws)
    assert any(len(set(d)) < 3 for d in draws)


def test_letters_of_one_family_move_together_in_the_report_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crl_bench.evaluation.agreement as ag

    # 3 families x 2 letters; each letter has one pair with a distinct label pair.
    pairs = [(PQ, PQ), (PQ, LAB), (LAB, LAB), (LAB, NC), (NC, NC), (NC, PQ)]
    a1, a2, fam = label_letters(pairs, family_size=2, per_letter=1)
    captured: list[dict[str, list[Any]]] = []
    real = ag.cluster_bootstrap

    def spy(clusters: Any, stat: Any, **kw: Any) -> Any:
        captured.append({k: list(v) for k, v in clusters.items()})
        return real(clusters, stat, **kw)

    monkeypatch.setattr(ag, "cluster_bootstrap", spy)
    compute_agreement(a1, a2, fam, n_resamples=20, seed=1)
    kappa_clusters = captured[0]
    # each family cluster holds the pairs of BOTH its letters
    assert {k: sorted(v) for k, v in kappa_clusters.items()} == {
        "F000": sorted([(PQ, PQ), (PQ, LAB)]),
        "F001": sorted([(LAB, LAB), (LAB, NC)]),
        "F002": sorted([(NC, NC), (NC, PQ)]),
    }
    # and a resample draws them together: pair counts of one family are always equal
    seen: list[Counter[tuple[str, str]]] = []

    def stat(items: list[tuple[str, str]]) -> float | None:
        seen.append(Counter(items))
        return 0.0

    real(kappa_clusters, stat, n_resamples=100, seed=1)
    assert all(c[(PQ, PQ)] == c[(PQ, LAB)] for c in seen)
    assert all(c[(NC, NC)] == c[(NC, PQ)] for c in seen)
    assert any(c[(PQ, PQ)] != c[(NC, NC)] for c in seen)


def test_few_clusters_warning_and_single_family_ci_undefined() -> None:
    a1, a2, fam = label_letters([(PQ, PQ), (LAB, LAB), (PQ, LAB), (LAB, PQ)] * 2, per_letter=2)
    res = compute_agreement(a1, a2, fam, n_resamples=50)  # 4 families
    text = render_agreement_report(res, round_name="pilot", sha_a1=SHA, sha_a2=SHA)
    assert "\u26a0 few clusters (4 families): CI unreliable" in text
    milestones = text.split("## Milestones")[1].split("## Extraction")[0]
    assert "few clusters (4 families)" in milestones
    one = {k: "F" for k in fam}
    res1 = compute_agreement(a1, a2, one, n_resamples=50)
    assert res1.classification.ci.lo is None
    assert "undefined (fewer than 2 families) \u26a0 few clusters (1 family)" in (
        render_agreement_report(res1, round_name="pilot", sha_a1=SHA, sha_a2=SHA)
    )


def test_many_clusters_have_no_cluster_warning() -> None:
    a1, a2, fam = label_letters([(PQ, PQ), (LAB, LAB), (PQ, LAB), (LAB, PQ)] * 5, per_letter=1)
    res = compute_agreement(a1, a2, fam, n_resamples=50)  # 20 families
    text = render_agreement_report(res, round_name="main", sha_a1=SHA, sha_a2=SHA)
    assert "few clusters" not in text


def test_high_skip_rate_is_flagged() -> None:
    from crl_bench.evaluation.agreement import BootstrapCI
    from crl_bench.evaluation.agreement import fmt_ci as fmt

    assert "resamples undefined" not in fmt(BootstrapCI(0.1, 0.9, 100, 96, 20))  # 4%
    flagged = fmt(BootstrapCI(0.1, 0.9, 100, 90, 20))  # 10%
    assert "\u26a0 10% resamples undefined \u2014 CI conditional/unreliable" in flagged
    # a real skip: 2 families, one with a constant label -> many resamples are single-category
    a1, a2, fam = label_letters([(PQ, PQ)] * 3 + [(LAB, PQ)] * 3, per_letter=3)
    res = compute_agreement(a1, a2, fam, n_resamples=200)
    assert res.classification.ci.n_defined < 200


# --- extraction ----------------------------------------------------------------------------


def test_extraction_precision_recall_f1_and_iou_distribution() -> None:
    # A1: 4 deficiencies; A2: 3. Matches: [0,100)~[0,100) (1.0), [200,300)~[200,260) (0.6),
    # [400,500)~[450,550) is 50/150 = 0.33 so no match. A1[400,500) and A2[450,550) unmatched.
    a1 = [letter("L1", "A1", [dfn(0, 100), dfn(200, 300), dfn(400, 500), dfn(600, 700)])]
    a2 = [letter("L1", "A2", [dfn(0, 100), dfn(200, 260), dfn(450, 550)])]
    res = compute_agreement(a1, a2, {"L1": "F"}, n_resamples=20)
    ex = res.extraction
    assert (ex.b_vs_a.n_a, ex.b_vs_a.n_b, ex.b_vs_a.matched) == (4, 3, 2)
    assert ex.b_vs_a.precision == pytest.approx(2 / 3)
    assert ex.b_vs_a.recall == pytest.approx(2 / 4)
    assert ex.b_vs_a.f1 == pytest.approx(2 * 2 / 7)
    assert ex.a_vs_b.precision == pytest.approx(2 / 4)  # roles swapped
    assert ex.a_vs_b.recall == pytest.approx(2 / 3)
    assert ex.symmetric_f1 == pytest.approx(4 / 7)
    assert ex.ious == [pytest.approx(0.6), 1.0]
    assert ex.iou_bins["1.0"] == 1
    assert ex.iou_bins["[0.6, 0.7)"] == 1
    assert sum(ex.iou_bins.values()) == 2
    assert ex.iou_summary["median"] == pytest.approx(0.8)


def test_only_letters_annotated_by_both_count() -> None:
    a1 = [letter("L1", "A1", [dfn()]), letter("L2", "A1", [dfn()]), letter("L9", "A1", [dfn()])]
    a2 = [letter("L1", "A2", [dfn()]), letter("L2", "A2", [dfn()]), letter("L7", "A2", [dfn()])]
    fam = {"L1": "F1", "L2": "F1", "L7": "F7", "L9": "F9"}
    res = compute_agreement(a1, a2, fam, n_resamples=10)
    assert res.letters_both == ["L1", "L2"]
    assert (res.only_a1, res.only_a2) == (["L9"], ["L7"])
    assert res.extraction.b_vs_a.n_a == 2  # L9 / L7 deficiencies are not counted
    assert res.n_families == 1


def test_no_deficiencies_gives_undefined_extraction_scores() -> None:
    a1 = [letter("L1", "A1", [], abstain="ABSTAIN: not a CRL")]
    a2 = [letter("L1", "A2", [], abstain="ABSTAIN: not a CRL")]
    res = compute_agreement(a1, a2, {"L1": "F"}, n_resamples=10)
    assert res.extraction.b_vs_a.f1 is None
    assert res.abstain_both == ["L1"]
    assert res.classification.kappa.kappa is None
    assert res.references[0].mean_all is None


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: ([letter("L1", "A1", []), letter("L1", "A1", [])], []), "twice"),
        (lambda: ([letter("L1", "A2", [])], []), "must hold A1"),
        (
            lambda: (
                [letter("L1", "A1", [])],
                [letter("L1", "A2", []).model_copy(update={"text_sha256": "b" * 64})],
            ),
            "different text",
        ),
        (lambda: ([letter("LX", "A1", [])], [letter("LX", "A2", [])]), "family_id"),
    ],
)
def test_incomparable_inputs_fail_loudly(make: Any, match: str) -> None:
    a1, a2 = make()
    with pytest.raises(AgreementError, match=match):
        compute_agreement(a1, a2, {"L1": "F"}, n_resamples=5)


# --- classification, UNREADABLE ------------------------------------------------------------


def test_classification_uses_matched_pairs_and_excludes_unreadable() -> None:
    a1 = [
        letter(
            "L1",
            "A1",
            [
                dfn(0, 50, PQ),
                dfn(100, 150, LAB),
                dfn(200, 250, NC, unreadable=True),  # excluded: A1 flagged
                dfn(300, 350, PQ),  # excluded: A2 flagged
                dfn(900, 950, PQ),  # unmatched
            ],
        )
    ]
    a2 = [
        letter(
            "L1",
            "A2",
            [
                dfn(0, 50, PQ),
                dfn(100, 150, PQ),
                dfn(200, 250, NC),
                dfn(300, 350, LAB, unreadable=True),
            ],
        )
    ]
    res = compute_agreement(a1, a2, {"L1": "F"}, n_resamples=20)
    cl = res.classification
    assert (cl.n_matched, cl.n_excluded_unreadable, cl.kappa.n) == (4, 2, 2)
    assert cl.kappa.raw_agreement == 0.5
    assert cl.categories == [PQ, LAB]  # codebook order; NC never counted
    assert cl.confusion == {PQ: {PQ: 1, LAB: 0}, LAB: {PQ: 1, LAB: 0}}
    assert cl.support_a1 == {PQ: 1, LAB: 1}
    assert cl.support_a2 == {PQ: 2, LAB: 0}
    u = res.unreadable
    # over ALL four matched pairs: A1 only, A2 only, neither x2
    assert (u.n, u.both, u.only_a1, u.only_a2, u.neither) == (4, 0, 1, 1, 2)
    # po = 2/4; pe = (1*1... ) A1 flags 1 of 4, A2 flags 1 of 4: pe = .25*.25 + .75*.75 = .625
    assert u.kappa.kappa == pytest.approx((0.5 - 0.625) / (1 - 0.625))


def test_unreadable_kappa_undefined_when_nobody_flags() -> None:
    a1, a2, fam = label_letters([(PQ, PQ), (PQ, LAB)])
    assert compute_agreement(a1, a2, fam, n_resamples=5).unreadable.kappa.kappa is None


# --- references ----------------------------------------------------------------------------


def test_jaccard_overall_and_origin_restriction() -> None:
    cfr = "21 CFR 211.68"
    a1 = [
        letter(
            "L1",
            "A1",
            [
                # d1: both cite 211.68 (accepted); A1 also adds 211.22 (annotator_added).
                dfn(
                    0,
                    50,
                    refs=[ref(cfr), ref("21 CFR 211.22", origin="annotator_added")],
                ),
                # d2: only A2 adds a reference.
                dfn(100, 150),
                # d3: neither cites anything.
                dfn(200, 250),
            ],
        )
    ]
    a2 = [
        letter(
            "L1",
            "A2",
            [
                dfn(0, 50, refs=[ref(cfr)]),
                dfn(100, 150, refs=[ref("ICH Q1A(R2)", origin="annotator_added")]),
                dfn(200, 250),
            ],
        )
    ]
    res = compute_agreement(a1, a2, {"L1": "F"}, n_resamples=20)
    allr, added, chosen = res.references
    # overall: d1 {211.68, 211.22} vs {211.68} = 1/2; d2 {} vs {Q1A} = 0; d3 both empty = 1.
    assert (allr.n_pairs, allr.n_both_empty) == (3, 1)
    assert allr.mean_all == pytest.approx((0.5 + 0 + 1) / 3)
    assert allr.mean_nonempty == pytest.approx((0.5 + 0) / 2)
    # annotator_added only: d1 {211.22} vs {} = 0; d2 {} vs {Q1A} = 0; d3 both empty.
    assert added.n_both_empty == 1
    assert added.mean_nonempty == pytest.approx(0.0)
    assert added.mean_all == pytest.approx(1 / 3)
    # no annotator_chosen references at all: every pair is both-empty.
    assert (chosen.n_both_empty, chosen.mean_nonempty) == (3, None)
    assert chosen.ci_nonempty.lo is None


def test_annotator_added_agreement_when_both_independently_add_the_same_target() -> None:
    t = "21 CFR 314.50"
    a1 = [letter("L1", "A1", [dfn(refs=[ref(t, origin="annotator_added")])])]
    a2 = [letter("L1", "A2", [dfn(refs=[ref(t, origin="annotator_added")])])]
    res = compute_agreement(a1, a2, {"L1": "F"}, n_resamples=20)
    assert res.references[1].mean_nonempty == 1.0
    assert res.references[1].n_both_empty == 0


def test_annotator_chosen_set_is_separate() -> None:
    a1 = [
        letter(
            "L1",
            "A1",
            [dfn(refs=[ref("21 CFR 211.68"), ref("ICH Q1A(R2)", source="annotator_chosen")])],
        )
    ]
    a2 = [letter("L1", "A2", [dfn(refs=[ref("ICH Q1A(R2)", source="annotator_chosen")])])]
    res = compute_agreement(a1, a2, {"L1": "F"}, n_resamples=20)
    assert res.references[0].mean_all == pytest.approx(0.5)
    assert res.references[2].name.startswith("source = annotator_chosen")
    assert res.references[2].mean_all == 1.0


def test_only_resolved_references_have_targets() -> None:
    amb = GoldReference.model_validate(
        {
            "text": "x",
            "source": "named_in_letter",
            "origin": "prediction_accepted",
            "status": "ambiguous",
            "targets": ["a", "b"],
        }
    )
    a1 = [letter("L1", "A1", [dfn(refs=[amb])])]
    a2 = [letter("L1", "A2", [dfn(refs=[ref("a")])])]
    res = compute_agreement(a1, a2, {"L1": "F"}, n_resamples=5)
    assert res.references[0].mean_all == 0.0  # {} vs {a}


# --- FDA requests --------------------------------------------------------------------------


def test_fda_request_matching_inside_matched_deficiencies() -> None:
    a1 = [
        letter(
            "L1",
            "A1",
            [
                dfn(0, 100, asks=[(0, 40), (50, 90)]),
                dfn(200, 300, asks=[(200, 250)]),  # deficiency unmatched: asks not counted
            ],
        )
    ]
    a2 = [letter("L1", "A2", [dfn(0, 100, asks=[(0, 40), (45, 55), (60, 70)])])]
    res = compute_agreement(a1, a2, {"L1": "F"}, n_resamples=5)
    p = res.requests.prf
    # (0,40) matches exactly; (50,90) vs (45,55): 5/45 no; vs (60,70): 10/40 no.
    assert (res.requests.n_matched_deficiencies, p.n_a, p.n_b, p.matched) == (1, 2, 3, 1)
    assert p.precision == pytest.approx(1 / 3)
    assert p.recall == pytest.approx(1 / 2)
    assert p.f1 == pytest.approx(2 / 5)


# --- report and CLI ------------------------------------------------------------------------


def _write(path: Path, rows: Sequence[GoldLetter]) -> None:
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), "utf-8")


def _manifest(path: Path, fam: dict[str, str]) -> None:
    rows = [
        {
            "letter_id": lid,
            "source_archive": "approved",
            "source_file_name": f"{lid}.pdf",
            "letter_date": "2020-01-01",
            "letter_type": "COMPLETE RESPONSE",
            "application_numbers": ["NDA 1"],
            "application_type": "NDA",
            "company_name": None,
            "family_id": f,
            "text_sha256": SHA,
            "text_chars": 10,
        }
        for lid, f in fam.items()
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")


def _cli(tmp_path: Path, round_: str, out_name: str = "agreement-t.md") -> tuple[Any, Path]:
    m = [[10, 2, 1], [3, 12, 2], [1, 3, 6]]
    a1, a2, fam = label_letters(matrix_pairs([PQ, LAB, NC], m), per_letter=4)
    a1.append(letter("ONLY1", "A1", [dfn()]))
    fam["ONLY1"] = "FX"
    _write(tmp_path / "a1.jsonl", a1)
    _write(tmp_path / "a2.jsonl", a2)
    _manifest(tmp_path / "openfda-crl-2026-10-05.jsonl", fam)
    out = tmp_path / out_name
    result = CliRunner().invoke(
        app,
        [
            "annotate",
            "agreement",
            str(tmp_path / "a1.jsonl"),
            str(tmp_path / "a2.jsonl"),
            "--out",
            str(out),
            "--round",
            round_,
            "--manifest-dir",
            str(tmp_path),
            "--disagreements-out",
            str(tmp_path / "dis.md"),
        ],
    )
    return result, out


def test_cli_writes_a_deterministic_text_free_report(tmp_path: Path) -> None:
    (tmp_path / "r1").mkdir()
    (tmp_path / "r2").mkdir()
    res1, out = _cli(tmp_path / "r1", "pilot")
    assert res1.exit_code == 0, res1.output
    assert str(tmp_path / "r1" / "dis.md") in res1.output  # M11: the disagreements path is echoed
    first = out.read_bytes()
    _, out2 = _cli(tmp_path / "r2", "pilot")
    assert first == out2.read_bytes()
    text = first.decode()
    assert "SECRETQUOTE" not in text
    assert "SECRETASK" not in text
    assert "`ONLY1`" in text  # letters in one file are listed
    assert "Only in A1 file (1" in text
    assert "20261010" in text
    assert (
        "\u03ba=0.538 on 40 pairs (A1 40 / A2 40 deficiencies; extraction F1 1.000; 0 excluded"
        in text
    )
    # pilot: M1 (0.5) passes, M2 (0.6) fails and is informational
    assert "M1 (pilot, kappa >= 0.5): **PASS** (applies to this round)" in text
    assert "M2 (full, kappa >= 0.6): **FAIL** (informational" in text
    assert "M1 (kappa >= 0.5): PASS \u2014 \u03ba=0.538 on 40 pairs" in res1.output
    assert "[applies to this round]" in res1.output.split("M2")[0]
    assert "M2 (kappa >= 0.6): FAIL" in res1.output
    assert "[applies" not in res1.output.split("M2")[1]


def test_cli_main_round_applies_m2(tmp_path: Path) -> None:
    res, out = _cli(tmp_path, "main")
    assert res.exit_code == 0, res.output
    assert "M2 (kappa >= 0.6): FAIL \u2014" in res.output
    assert res.output.count("[applies to this round]") == 1
    assert res.output.split("M2")[1].count("[applies to this round]") == 1
    assert "Applicable milestone: **M2 (full, kappa >= 0.6)**" in out.read_text()


def test_disagreements_go_to_a_separate_file_and_the_report_keeps_counts(tmp_path: Path) -> None:
    _, out = _cli(tmp_path, "main")
    text = out.read_text()
    assert "- category: 12" in text  # 40 pairs, 28 on the diagonal
    assert "L00" not in text.split("## Disagreements")[1]
    dis = (tmp_path / "dis.md").read_text()
    assert "| category | L00" in dis
    assert "ONLY1" not in dis  # letters in one file are never compared
    assert "SECRETQUOTE" not in dis


def test_cli_requires_the_round_flag(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["annotate", "agreement", "x", "y", "--out", str(tmp_path / "o.md")]
    )
    assert result.exit_code != 0


def test_cli_reports_incomparable_inputs_cleanly(tmp_path: Path) -> None:
    _write(tmp_path / "a1.jsonl", [letter("L1", "A1", [dfn()])])
    _write(tmp_path / "a2.jsonl", [letter("L1", "A2", [dfn()])])
    _manifest(tmp_path / "openfda-crl-2026-10-05.jsonl", {"OTHER": "F"})
    result = CliRunner().invoke(
        app,
        [
            "annotate",
            "agreement",
            str(tmp_path / "a1.jsonl"),
            str(tmp_path / "a2.jsonl"),
            "--out",
            str(tmp_path / "o.md"),
            "--round",
            "pilot",
            "--manifest-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 1
    assert "family_id" in result.output
    assert not (tmp_path / "o.md").exists()
