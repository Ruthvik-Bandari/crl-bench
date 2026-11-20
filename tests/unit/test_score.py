"""Model-vs-gold scoring: every metric against a hand-computed value on synthetic data."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.evaluation.agreement import cluster_bootstrap, fmt_ci
from crl_bench.evaluation.score import (
    DEV_BANNER,
    GoldItem,
    LetterInfo,
    RefRowLite,
    Rq4Item,
    ScoreError,
    ScoreSetup,
    T2Sample,
    T3Sample,
    _clusters,
    _h4_section,
    abstention,
    accuracy,
    aurc,
    check_anchor,
    ece,
    hit_at_k,
    macro_f1,
    nonexistent_rate,
    offered_targets,
    render_score,
    request_coverage,
    risk_coverage,
    rq4_agreement,
    rq4_buckets,
    rq4_groups,
    rq4_independence,
    rq4_pass_at_1,
    rq4_pass_hat_k,
    secondary_match_rate,
    section_hit_at_k,
    select_records,
    t1_prf,
    t1_sample,
    t3_sample,
    targets_match,
)
from crl_bench.hashing import cache_key, canonical_json, sha256_text
from crl_bench.references.resolve import Catalogs
from crl_bench.runs.cache import ResponseCache
from crl_bench.schemas import (
    Category,
    CharSpan,
    CitationStatus,
    ClassificationMappingOutput,
    Condition,
    ExtractionOutput,
    GoldDeficiency,
    GoldFdaRequest,
    GoldLetter,
    GoldReference,
    RawReference,
    ResolvedReference,
    RunKey,
    RunRecord,
    SourceArchive,
    Task,
)

PQ, CE, LB = Category.PRODUCT_QUALITY, Category.CLINICAL_EFFICACY, Category.LABELING
NOW = datetime(2026, 10, 10, tzinfo=UTC)


# --- T2 builders ---------------------------------------------------------------------------


def s2(
    n: int,
    gold: Category = PQ,
    pred: Category | None = PQ,
    conf: float | None = 0.9,
    *,
    unreadable: bool = False,
    abstained: bool = False,
    trial: int = 0,
    gold_secondary: Category | None = None,
    secondary: Category | None = None,
) -> T2Sample:
    answered = pred is not None and not abstained
    return T2Sample(
        f"crl-{n}#g1",
        f"crl-{n}",
        f"fam-{n}",
        trial,
        gold,
        gold_secondary,
        unreadable,
        answered,
        abstained,
        pred if answered else None,
        secondary if answered else None,
        conf,
    )


def test_ece_hand_computed_ten_bin_example() -> None:
    # bin 9 (0.9, 1.0]: conf .95 x2, one correct  -> 2/4 * |0.5 - 0.95| = 0.225
    # bin 5 (0.5, 0.6]: conf .55, correct         -> 1/4 * |1.0 - 0.55| = 0.1125
    # bin 0 [0.0, 0.1]: conf .05, wrong           -> 1/4 * |0.0 - 0.05| = 0.0125
    samples = [
        s2(1, conf=0.95),
        s2(2, pred=CE, conf=0.95),
        s2(3, conf=0.55),
        s2(4, pred=CE, conf=0.05),
    ]
    assert ece(samples) == pytest.approx(0.35)


def test_ece_bins_are_lo_exclusive_hi_inclusive() -> None:
    # 0.3 is in (0.2, 0.3], 0.35 in (0.3, 0.4]: two bins, 1/2 * 0.7 + 1/2 * 0.35 = 0.525
    assert ece([s2(1, conf=0.3), s2(2, pred=CE, conf=0.35)]) == pytest.approx(0.525)
    # 0.9 in (0.8, 0.9] (wrong: 0.9), 1.0 in (0.9, 1.0] (right: 0): 1/2 * 0.9 = 0.45
    assert ece([s2(1, conf=1.0), s2(2, pred=CE, conf=0.9)]) == pytest.approx(0.45)
    # 0.0 and 0.1 share the first bin [0, 0.1]: acc 0.5, conf 0.05 -> 0.45
    assert ece([s2(1, conf=0.0), s2(2, pred=CE, conf=0.1)]) == pytest.approx(0.45)


def test_ece_float_guard_rounds_to_1e9_but_keeps_real_edge_crossings() -> None:
    # 0.1000001 is above the 0.1 edge: bin 1 apart from the 0.1 sample in bin 0
    # (0.5 * |1 - 0.1| + 0.5 * |0 - 0.1000001| = 0.50000005; one shared bin would give 0.39999995)
    apart = ece([s2(1, conf=0.1), s2(2, pred=CE, conf=0.1000001)])
    assert apart == pytest.approx(0.50000005, abs=1e-9)
    # 0.1 * 3 is 0.30000000000000004 but still sits in (0.2, 0.3] with 0.3: one bin, 0.2
    assert 0.1 * 3 > 0.3
    assert ece([s2(1, conf=0.1 * 3), s2(2, pred=CE, conf=0.3)]) == pytest.approx(0.2)


def test_ece_excludes_abstentions_unreadable_and_failures() -> None:
    samples = [
        s2(1, conf=0.8),  # the only counted sample: correct at 0.8 -> |1 - 0.8| = 0.2
        s2(2, pred=None, conf=0.1, abstained=True),
        s2(3, conf=0.99, unreadable=True),
        s2(4, pred=None, conf=None),  # failed sample, no confidence
    ]
    assert ece(samples) == pytest.approx(0.2)
    assert ece([s2(1, pred=None, conf=0.1, abstained=True)]) is None


def test_risk_coverage_and_aurc_hand_computed() -> None:
    # sorted by confidence: correct flags T T F T F at .9 .8 .7 .6 .5
    flags = [True, True, False, True, False]
    samples = [s2(i, pred=PQ if ok else CE, conf=0.9 - 0.1 * i) for i, ok in enumerate(flags)]
    rc = risk_coverage(samples)
    assert rc is not None
    assert rc[20] == 0.0
    assert rc[40] == 0.0
    assert rc[60] == pytest.approx(1 / 3)
    assert rc[80] == pytest.approx(0.25)
    assert rc[100] == pytest.approx(0.4)
    # mean over k of errors(k)/k = (0 + 0 + 1/3 + 1/4 + 2/5) / 5 = 59/300
    assert aurc(samples) == pytest.approx(59 / 300)
    assert aurc([]) is None
    assert risk_coverage([]) is None


def test_abstention_precision_recall_and_accuracy_handling() -> None:
    samples = [
        s2(1),  # readable, correct
        s2(2, pred=None, conf=0.1, abstained=True),  # readable abstention: incorrect
        s2(3, pred=None, conf=0.1, abstained=True, unreadable=True),  # correct abstention
        s2(4, unreadable=True),  # unreadable but answered: missed abstention
        s2(5, pred=None, conf=None, unreadable=True),  # unreadable, failed: missed abstention
    ]
    assert accuracy(samples) == 0.5  # 2 readable samples; UNREADABLE items excluded
    precision, recall = abstention(samples)
    assert precision == pytest.approx(1 / 2)  # 1 of 2 abstentions were on UNREADABLE items
    assert recall == pytest.approx(1 / 3)  # 1 of 3 UNREADABLE samples abstained
    assert abstention([s2(1)]) == (None, None)


def test_macro_f1_hand_computed_and_unreadable_excluded() -> None:
    samples = [
        s2(1, gold=PQ, pred=PQ),
        s2(2, gold=PQ, pred=CE),
        s2(3, gold=CE, pred=CE),
        s2(4, gold=LB, pred=None, abstained=True, conf=0.1),
        s2(5, gold=LB, pred=LB, unreadable=True),  # excluded
    ]
    # PQ: tp1 fp0 fn1 -> 2/3; CE: tp1 fp1 fn0 -> 2/3; LB: tp0 -> 0; macro = 4/9
    assert macro_f1(samples) == pytest.approx(4 / 9)
    assert macro_f1([s2(1, unreadable=True)]) is None


def test_secondary_match_rate_is_separate_from_accuracy() -> None:
    samples = [
        s2(1, gold_secondary=CE, secondary=CE),
        s2(2, gold_secondary=CE, secondary=LB),
        s2(3, gold_secondary=None, secondary=None),  # both absent: a match
        s2(4, pred=CE, gold_secondary=LB, secondary=LB),  # wrong primary, still counted here
    ]
    assert secondary_match_rate(samples) == pytest.approx(3 / 4)
    assert accuracy(samples) == pytest.approx(3 / 4)


# --- T3 hierarchy --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("21 CFR 314.50", "21 CFR 314", True),  # predicted section, gold part
        ("21 CFR 314.50", "21 CFR 314.50", True),
        ("21 CFR 314", "21 CFR 314", True),
        ("21 CFR 314", "21 CFR 314.50", False),  # a bare part does not find the gold section
        ("21 CFR 314.50", "21 CFR 314.51", False),
        ("21 CFR 314.5", "21 CFR 314.50", False),  # not a string prefix match
        ("21 CFR 31", "21 CFR 314", False),
        ("21 CFR 314.50", "21 CFR 3140", False),
        ("Q1A", "Q1A(R2)", True),  # either side lacks the revision: code level
        ("Q1A(R2)", "Q1A", True),
        ("Q1A(R2)", "Q1A(R2)", True),
        ("Q1A(R1)", "Q1A(R2)", False),
        ("Q1A", "Q1AB", False),
        ("Q1A(R2)", "Q1B", False),
        ("some-guidance-id", "some-guidance-id", True),
        ("some-guidance-id", "some-guidance-id-2", False),  # guidance matches exactly
        ("21 CFR 314", "Q1A", False),
        ("PHS Act 351(a)", "PHS Act 351(a)", True),
    ],
)
def test_targets_match_hierarchy(pred: str, gold: str, expected: bool) -> None:
    assert targets_match(pred, gold) is expected


def sample3(
    offers: list[set[str]],
    gold: set[str],
    chosen: set[str] | None = None,
    rows: list[RefRowLite] | None = None,
) -> T3Sample:
    return T3Sample(
        "crl-1#g1",
        "crl-1",
        "fam-1",
        0,
        frozenset(gold),
        frozenset(chosen or set()),
        tuple(tuple(sorted(o)) for o in offers),
        tuple(rows or []),
        len(offers),
        0,
        0,
    )


def test_hit_at_k_rank_cut_offs_and_eligibility() -> None:
    offers = [{"a"}, {"b"}, {"c"}, {"d"}]
    assert hit_at_k(sample3(offers, {"a"}), 1) is True
    assert hit_at_k(sample3(offers, {"c"}), 1) is False
    assert hit_at_k(sample3(offers, {"c"}), 3) is True
    assert hit_at_k(sample3(offers, {"d"}), 3) is False  # fourth is beyond Hit@3
    assert hit_at_k(sample3(offers, set()), 3) is None  # no gold target: not eligible
    assert hit_at_k(sample3([], {"a"}), 1) is False  # no prediction: a miss


def test_hit_at_k_annotator_chosen_view() -> None:
    s = sample3([{"x"}, {"y"}], gold={"x", "y"}, chosen={"y"})
    assert hit_at_k(s, 1) is True  # overall: x is a gold target
    assert hit_at_k(s, 1, chosen_only=True) is False  # chosen gold is y, ranked second
    assert hit_at_k(s, 3, chosen_only=True) is True
    assert hit_at_k(sample3([{"x"}], {"x"}), 1, chosen_only=True) is None


def test_hit_at_k_uses_hierarchy() -> None:
    assert hit_at_k(sample3([{"21 CFR 314.50"}], {"21 CFR 314"}), 1) is True
    assert hit_at_k(sample3([{"21 CFR 314"}], {"21 CFR 314.50"}), 1) is False
    assert hit_at_k(sample3([{"Q1A"}], {"Q1A(R2)"}), 1) is True


def test_section_hit_at_3_is_cfr_exact_section() -> None:
    gold = {"21 CFR 314.50", "some-guidance"}
    assert section_hit_at_k(sample3([{"21 CFR 314.50"}], gold), 3) is True
    assert section_hit_at_k(sample3([{"21 CFR 314.51"}], gold), 3) is False
    assert section_hit_at_k(sample3([{"a"}, {"b"}, {"c"}, {"21 CFR 314.50"}], gold), 3) is False
    assert section_hit_at_k(sample3([{"21 CFR 314"}], gold), 3) is False  # part is not a section
    assert section_hit_at_k(sample3([{"21 CFR 314.50"}], {"21 CFR 314"}), 3) is None  # no section
    assert section_hit_at_k(sample3([{"21 CFR 314.50"}], {"some-guidance"}), 3) is None


def _resolved(kind: str, status: CitationStatus, targets: list[str]) -> ResolvedReference:
    ref = RawReference(kind=kind, span=CharSpan(start=0, end=3), raw="x")  # type: ignore[arg-type]
    return ResolvedReference(ref=ref, status=status, targets=targets, reason="r")


def test_offered_targets_ambiguous_ich_offers_bare_code_only() -> None:
    amb_ich = _resolved("ich", CitationStatus.AMBIGUOUS, ["Q1A(R1)", "Q1A(R2)"])
    assert offered_targets([amb_ich]) == ("Q1A",)
    assert hit_at_k(sample3([set(offered_targets([amb_ich]))], {"Q1A(R2)"}), 1) is True
    assert (
        offered_targets([_resolved("fda_guidance", CitationStatus.AMBIGUOUS, ["g1", "g2"])]) == ()
    )
    assert offered_targets([_resolved("cfr", CitationStatus.UNRESOLVED, [])]) == ()
    res = _resolved("cfr", CitationStatus.RESOLVED, ["21 CFR 211.68"])
    assert offered_targets([res]) == ("21 CFR 211.68",)


def test_nonexistent_rate_is_verified_invalid_over_all_rows() -> None:
    rows = [
        RefRowLite("cfr", "verified_invalid", "x"),
        RefRowLite("cfr", "resolved", "paragraph not checked"),
        RefRowLite("fda_guidance", "unverifiable", "x"),
        RefRowLite("ich", "verified_invalid", "x"),
    ]
    assert nonexistent_rate([sample3([], set(), rows=rows)]) == pytest.approx(2 / 4)
    assert nonexistent_rate([sample3([], set())]) is None


# --- gold fixtures -------------------------------------------------------------------------

TEXT = (
    "Dear Sponsor,\n"
    "1. We cannot approve because stability data are missing. Provide twelve months of data.\n"
    "2. The facility inspection found violations of 21 CFR 211.68(a). Correct the violations now.\n"
)
Q1 = "1. We cannot approve because stability data are missing. Provide twelve months of data."
Q2 = "2. The facility inspection found violations of 21 CFR 211.68(a). Correct the violations now."
R1 = "Provide twelve months of data."
R2 = "Correct the violations now."


def _span(q: str) -> CharSpan:
    i = TEXT.index(q)
    return CharSpan(start=i, end=i + len(q))


def _gold_letter(letter_id: str = "crl-a", sha: str = "a" * 64) -> GoldLetter:
    def d(q: str, req: str, cat: Category, refs: list[GoldReference]) -> GoldDeficiency:
        sp = _span(req)
        return GoldDeficiency(
            span=_span(q),
            quote=q,
            primary_category=cat,
            references=refs,
            fda_requests=[GoldFdaRequest(span=sp, quote=req)],
        )

    cfr = GoldReference(
        text="21 CFR 211.68",
        source="named_in_letter",
        origin="prediction_accepted",
        status=CitationStatus.RESOLVED,
        targets=["21 CFR 211.68"],
    )
    return GoldLetter(
        letter_id=letter_id,
        text_sha256=sha,
        annotator="A1",
        deficiencies=[d(Q1, R1, PQ, []), d(Q2, R2, Category.FACILITY_INSPECTIONS, [cfr])],
    )


def test_check_anchor_refuses_a_changed_canonical_text() -> None:
    gold = _gold_letter(sha="a" * 64)
    check_anchor([gold], {"crl-a": "a" * 64})  # matches: fine
    with pytest.raises(ScoreError, match="committed extraction anchor"):
        check_anchor([gold], {"crl-a": "b" * 64})
    with pytest.raises(ScoreError, match="committed extraction anchor"):
        check_anchor([gold], {})  # not in the committed manifest at all


# --- T1 ------------------------------------------------------------------------------------


def test_t1_sample_perfect_and_request_coverage() -> None:
    gold = _gold_letter()
    out = ExtractionOutput.model_validate(
        {
            "deficiencies": [
                {"quote": Q1, "summary": "s", "fda_requests": ["Provide twelve months of data"]},
                {"quote": Q2, "summary": "s", "fda_requests": ["Fix everything else entirely"]},
            ]
        }
    )
    s = t1_sample(gold, "fam-a", 0, TEXT, out)
    assert (s.n_gold, s.n_pred, s.n_match) == (2, 2, 2)
    assert s.tiers == ("1", "1")
    assert t1_prf([s]) == (1.0, 1.0, 1.0)
    # gold requests: R1 covered (5 of 5 tokens present); R2 "Correct the violations now."
    # shares no token with "Fix everything else entirely" -> 1 of 2 covered
    assert request_coverage([s]) == 0.5


def test_t1_failed_sample_predicts_nothing_and_pools_micro() -> None:
    gold = _gold_letter()
    good = t1_sample(
        gold,
        "fam-a",
        0,
        TEXT,
        ExtractionOutput.model_validate(
            {"deficiencies": [{"quote": Q1, "summary": "s"}, {"quote": "invented", "summary": "s"}]}
        ),
    )
    bad = t1_sample(gold, "fam-a", 1, TEXT, None)
    assert (bad.n_pred, bad.n_match, bad.n_gold) == (0, 0, 2)
    assert good.tiers == ("1", "0")  # an unlocated quote is a false positive
    # pooled: matched 1, predicted 2, gold 4 -> P 0.5, R 0.25, F1 1/3
    p, r, f1 = t1_prf([good, bad])
    assert (p, r) == (0.5, 0.25)
    assert f1 == pytest.approx(1 / 3)


def test_request_coverage_threshold_is_point_eight() -> None:
    gold = _gold_letter()
    base = {"quote": Q1, "summary": "s"}
    # R1 has 5 tokens; 4 of 5 present = 0.8 -> covered
    four = ExtractionOutput.model_validate(
        {"deficiencies": [{**base, "fda_requests": ["provide twelve months of"]}]}
    )
    three = ExtractionOutput.model_validate(
        {"deficiencies": [{**base, "fda_requests": ["provide twelve months"]}]}
    )
    assert request_coverage([t1_sample(gold, "f", 0, TEXT, four)]) == 0.5
    assert request_coverage([t1_sample(gold, "f", 0, TEXT, three)]) == 0.0


# --- RQ4 -----------------------------------------------------------------------------------


def test_pass_hat_k_against_independence_and_agreement() -> None:
    def it(n: int, correct: str, labels: str) -> Rq4Item:
        return Rq4Item(f"i{n}", f"f{n}", False, tuple(c == "T" for c in correct), tuple(labels))

    items = [
        it(1, "TTT", "xxx"),
        it(2, "TTT", "xxx"),
        it(3, "TFT", "xyx"),
        it(4, "FFF", "abc"),
    ]
    assert rq4_pass_at_1(items) == pytest.approx(8 / 12)
    assert rq4_pass_hat_k(items) == pytest.approx(2 / 4)  # items right on all 3 trials
    assert rq4_independence(items) == pytest.approx((8 / 12) ** 3)  # 8/27
    # agreement per item: 1, 1, 1/3 (one agreeing pair of three), 0 -> mean 7/12
    assert rq4_agreement(items) == pytest.approx(7 / 12)
    # the observed pass^3 (0.5) exceeds p^3 (0.296): item heterogeneity, not just arithmetic


def test_rq4_needs_two_trials_and_skips_unreadable() -> None:
    single = [
        Rq4Item("i1", "f1", False, (True,), ("x",)),
        Rq4Item("i2", "f2", False, (False,), ("y",)),
    ]
    assert rq4_pass_at_1(single) == 0.5
    assert rq4_pass_hat_k(single) is None
    assert rq4_agreement(single) is None
    mixed = [
        Rq4Item("i1", "f1", False, (True, True), ("x", "x")),
        Rq4Item("i2", "f2", True, (False, False), ("y", "y")),  # UNREADABLE: left out of accuracy
    ]
    assert rq4_pass_at_1(mixed) == 1.0
    assert rq4_pass_hat_k(mixed) == 1.0


# --- records, cache, groups ----------------------------------------------------------------

T23_SHA = "c" * 64
T1_SHA = "d" * 64
SCHEMA_SHA = "e" * 64
VERSION = "fake:1b@sha256:abc123abc123"


def _fields_sha(fields: dict[str, str]) -> str:
    return sha256_text(canonical_json(fields))


def _record(
    item_id: str,
    trial: int,
    payload: dict[str, object] | None,
    *,
    task: Task = Task.T2_CLASSIFICATION,
    fields: dict[str, str] | None = None,
    status: str = "ok",
    temperature: float = 0.7,
    prompt_sha: str | None = None,
    schema_sha: str = SCHEMA_SHA,
) -> RunRecord:
    key = RunKey(
        task=task,
        condition=Condition.CLOSED_BOOK,
        item_id=item_id,
        model="fake",
        model_version=VERSION,
        prompt_sha256=prompt_sha or (T1_SHA if task is Task.T1_EXTRACTION else T23_SHA),
        input_sha256=_fields_sha(fields or {}),
        output_schema_sha256=schema_sha,
        params={"temperature": temperature, "seed": 100 + trial, "trial_id": trial},
        trial_id=trial,
    )
    return RunRecord(
        key=key,
        cache_key=cache_key(key),
        status=status,  # type: ignore[arg-type]
        raw_response=None if payload is None else json.dumps(payload),
        started_at=NOW,
        finished_at=NOW,
    )


def _t23(
    cat: str = "product_quality",
    conf: float = 0.8,
    refs: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "primary_category": cat,
        "secondary_category": None,
        "confidence": conf,
        "references": refs or [],
        "abstain_reason": None,
    }


def test_rq4_groups_complete_and_incomplete_via_missing_runs(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache")
    recs = [
        _record("crl-a#g1", 0, _t23()),
        _record("crl-a#g1", 1, _t23()),  # complete
        _record("crl-b#g1", 0, _t23()),  # trial 1 never ran
        _record("crl-c#g1", 0, _t23()),
        _record("crl-c#g1", 1, None, status="error"),  # trial 1 errored
    ]
    for r in recs:
        cache.put(r)
    complete, k, gaps = rq4_groups(recs, cache)
    assert k == 2
    assert [[r.key.trial_id for r in g] for g in complete] == [[0, 1]]
    assert complete[0][0].key.item_id == "crl-a#g1"
    assert [(m.item_id, m.trial, m.reason) for m in gaps] == [
        ("crl-b#g1", 1, "absent"),
        ("crl-c#g1", 1, "error"),
    ]


def test_select_records_refuses_mixed_parameter_sets_and_versions() -> None:
    a, b = _record("crl-a#g1", 0, _t23()), _record("crl-a#g1", 1, _t23(), temperature=0.0)
    kwargs = {
        "model": "fake",
        "model_version": None,
        "task": Task.T2_CLASSIFICATION,
        "condition": Condition.CLOSED_BOOK,
        "prompt_sha256": T23_SHA,
        "item_ids": {"crl-a#g1"},
    }
    with pytest.raises(ScoreError, match="parameter sets"):
        select_records([a, b], **kwargs)  # type: ignore[arg-type]
    assert len(select_records([a], **kwargs)) == 1  # type: ignore[arg-type]
    assert select_records([a], **{**kwargs, "model": "other"}) == []  # type: ignore[arg-type]


# --- end to end on synthetic gold and records ----------------------------------------------


def _setup(split: str = "test", headline: bool = True) -> ScoreSetup:
    return ScoreSetup(
        gold_version="v1",
        split=split,
        model="fake",
        model_version=VERSION,
        condition="closed_book",
        t1_prompt="t1_extraction.v2",
        t1_prompt_sha256=T1_SHA,
        t23_prompt="t2t3_classify_map_closed.v1",
        t23_prompt_sha256=T23_SHA,
        export="2026-10-05",
        anchor_digest="f" * 64,
        headline=headline,
    )


def _world(
    tmp_path: Path, trials: int = 2
) -> tuple[
    list[GoldLetter], dict[str, LetterInfo], ResponseCache, list[RunRecord], list[RunRecord]
]:
    golds = [_gold_letter("crl-a"), _gold_letter("crl-b")]
    letters = {
        "crl-a": LetterInfo(TEXT, date(2020, 1, 1), "fam-a"),
        "crl-b": LetterInfo(TEXT, date(2020, 1, 1), "fam-b"),
    }
    cache = ResponseCache(tmp_path / "cache")
    t1: list[RunRecord] = []
    t23: list[RunRecord] = []
    for g in golds:
        for t in range(trials):
            t1.append(
                _record(
                    g.letter_id,
                    t,
                    {
                        "deficiencies": [
                            {"quote": Q1, "summary": "s", "fda_requests": [R1]},
                            {"quote": Q2, "summary": "s", "fda_requests": [R2]},
                        ],
                        "abstain_reason": None,
                    },
                    task=Task.T1_EXTRACTION,
                    fields={"letter_text": TEXT},
                )
            )
            for i, (q, cat) in enumerate(
                ((Q1, "product_quality"), (Q2, "facility_inspections")), 1
            ):
                refs = [{"reference": "21 CFR 211.68(a)", "citation_ids": []}] if i == 2 else []
                t23.append(
                    _record(
                        f"{g.letter_id}#g{i}",
                        t,
                        _t23(cat, 0.9, refs),
                        fields={"deficiency_text": q},
                    )
                )
    for r in (*t1, *t23):
        cache.put(r)
    return golds, letters, cache, t1, t23


def test_render_score_end_to_end_hand_checked(tmp_path: Path, real_catalogs: Catalogs) -> None:
    golds, letters, cache, t1, t23 = _world(tmp_path)
    report = render_score(_setup(), golds, letters, t1, t23, cache, real_catalogs, n_resamples=50)
    assert "micro precision: 1.000" in report
    assert "micro recall: 1.000" in report
    assert "D-010 request coverage" in report
    assert "not de-duplicated" in report  # M9: repeated citations each take a rank
    assert "- accuracy: 1.000" in report
    assert "- ECE (10 equal-width bins; answered readable samples): 0.100" in report  # |1-0.9|
    assert "document-level Hit@1 (eligible samples 4): 1.000" in report  # 2 letters x 2 trials
    assert "missing 0 (absent 0, error 0)" in report
    assert "pass^2" in report
    assert "expected p^2 under independence (pass@1^2): 1.000" in report
    assert "run-to-run agreement" in report
    assert "| cfr | 0 | 4 | 0 | 0 | 0 | 0 | 4 |" in report  # 211.68(a): paragraph not checked
    assert DEV_BANNER not in report
    assert "headline-eligible" in report
    # aggregates only: no letter text, no quotes
    for fragment in (Q1[:30], "stability data", "Dear Sponsor"):
        assert fragment not in report
    # deterministic
    again = render_score(_setup(), golds, letters, t1, t23, cache, real_catalogs, n_resamples=50)
    assert again == report


def test_render_score_dev_banner_and_single_trial_na(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    golds, letters, cache, t1, t23 = _world(tmp_path, trials=1)
    report = render_score(
        _setup("dev", headline=False), golds, letters, t1, t23, cache, real_catalogs, n_resamples=20
    )
    assert report.startswith(f"> **{DEV_BANNER}**")
    assert "not a headline result" in report
    assert "pass^k: n/a" in report
    assert "run-to-run agreement: n/a" in report


def test_render_score_lists_incomplete_groups_and_missing(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    golds, letters, _cache, t1, t23 = _world(tmp_path)
    dropped = [r for r in t23 if not (r.key.item_id == "crl-b#g2" and r.key.trial_id == 1)]
    # rebuild the cache without the dropped record
    cache2 = ResponseCache(tmp_path / "cache2")
    for r in (*t1, *dropped):
        cache2.put(r)
    report = render_score(
        _setup(), golds, letters, t1, dropped, cache2, real_catalogs, n_resamples=20
    )
    assert "missing 1 (absent 1, error 0)" in report
    assert "1 incomplete groups excluded" in report
    assert "crl-b#g2 trial 1 (absent)" in report


def test_t3_sample_resolves_on_the_letter_date(real_catalogs: Catalogs) -> None:
    item = GoldItem("crl-a#g2", "crl-a", "fam-a", _gold_letter().deficiencies[1])
    out = ClassificationMappingOutput.model_validate(
        _t23(
            refs=[
                {"reference": "21 CFR 211.68(a)", "citation_ids": ["doc#1#0"]},
                {"reference": "Guidance for Industry: Imaginary Widget Controls"},
                {"reference": "21 CFR 99999.1"},
            ]
        )
    )
    s = t3_sample(item, 0, out, date(2020, 1, 1), real_catalogs)
    assert s.gold_targets == frozenset({"21 CFR 211.68"})
    assert s.offers[0] == ("21 CFR 211.68",)
    assert hit_at_k(s, 1) is True
    by_kind = {(r.kind, r.status) for r in s.rows}
    assert ("cfr", "resolved") in by_kind
    assert ("fda_guidance", "unverifiable") in by_kind
    assert (s.n_refs, s.n_fabricated_refs, s.n_fabricated_ids) == (3, 1, 1)
    # a part-level gold target is hit by a section prediction
    part = GoldDeficiency.model_validate(
        {
            **item.deficiency.model_dump(),
            "references": [
                GoldReference(
                    text="21 CFR 211",
                    source="annotator_chosen",
                    origin="annotator_added",
                    status=CitationStatus.RESOLVED,
                    targets=["21 CFR 211"],
                ).model_dump()
            ],
        }
    )
    s2_ = t3_sample(
        GoldItem("crl-a#g2", "crl-a", "fam-a", part), 0, out, date(2020, 1, 1), real_catalogs
    )
    assert hit_at_k(s2_, 1) is True
    assert hit_at_k(s2_, 1, chosen_only=True) is True
    assert section_hit_at_k(s2_, 3) is None  # gold has no section


# --- CLI refusals --------------------------------------------------------------------------


def test_cli_refuses_a_dev_headline(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app,
        [
            "score",
            "--gold",
            "v1",
            "--split",
            "dev",
            "--model",
            "m",
            "--headline",
            "--out",
            str(tmp_path / "score-x.md"),
        ],
    )
    assert res.exit_code == 1
    assert "never a headline" in res.output
    assert not (tmp_path / "score-x.md").exists()


def test_cli_refuses_a_missing_frozen_gold(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app,
        [
            "score",
            "--gold",
            "v9",
            "--split",
            "test",
            "--model",
            "m",
            "--out",
            str(tmp_path / "score-x.md"),
        ],
    )
    assert res.exit_code == 1
    assert not (tmp_path / "score-x.md").exists()


def test_cli_refuses_a_redirected_input_on_the_test_split(tmp_path: Path) -> None:
    for redirect in (
        ["--gold-dir", str(tmp_path)],
        ["--manifest-dir", str(tmp_path)],
        ["--export", "2000-01-01"],
    ):
        res = CliRunner().invoke(
            app,
            ["score", "--gold", "v1", "--split", "test", "--model", "m", *redirect,
             "--out", str(tmp_path / "score-x.md")],
        )  # fmt: skip
        assert res.exit_code == 1, redirect
        assert "defaults" in res.output
    assert not (tmp_path / "score-x.md").exists()


# --- smoke: the PR 4 pilot cache against a synthetic gold built from its own T1 output -----

REPO = Path(__file__).resolve().parents[2]


def test_smoke_pilot_cache_scores_p_r_equal_one() -> None:
    from crl_bench.evaluation.quotes import match_quote
    from crl_bench.pilot import T1_PROMPT, discover_model_version, load_letter_texts
    from crl_bench.prompts import load_prompt

    interim = REPO / "data" / "interim"
    cache_root = REPO / "runs" / "cache"
    selection = REPO / "data" / "manifests" / "pilot-selection-2026-10-05.json"
    if (
        not (interim / "letters" / "2026-10-05" / "extracted.jsonl").is_file()
        or not cache_root.is_dir()
    ):
        pytest.skip("data/interim or runs/cache absent")
    ids = json.loads(selection.read_text("utf-8"))["letter_ids"]
    cache = ResponseCache(cache_root)
    template = load_prompt(T1_PROMPT)
    try:
        version = discover_model_version(cache, "ollama-crl-qwen2.5-14b-16k", template, ids)
    except ValueError:
        pytest.skip("no pilot T1 records in runs/cache")
    texts = load_letter_texts(interim, "2026-10-05", ids)
    records = select_records(
        list(cache.iter_records()),
        model="ollama-crl-qwen2.5-14b-16k",
        model_version=version,
        task=Task.T1_EXTRACTION,
        condition=Condition.CLOSED_BOOK,
        prompt_sha256=template.sha256,
        item_ids=set(ids),
    )
    samples = []
    for rec in records:
        if rec.key.trial_id != 0 or rec.status != "ok" or rec.raw_response is None:
            continue
        out = ExtractionOutput.model_validate_json(rec.raw_response)
        text = texts[rec.key.item_id]
        defs = []
        for d in out.deficiencies:
            m = match_quote(d.quote, text)
            assert m.start is not None
            assert m.end is not None
            defs.append(
                GoldDeficiency(
                    span=CharSpan(start=m.start, end=m.end),
                    quote=text[m.start : m.end],
                    primary_category=PQ,
                )
            )
        gold = GoldLetter(
            letter_id=rec.key.item_id, text_sha256="0" * 64, annotator="A1", deficiencies=defs
        )
        samples.append(t1_sample(gold, "fam", 0, text, out))
    assert samples
    assert t1_prf(samples) == (1.0, 1.0, 1.0)


# --- round 1 fixes -------------------------------------------------------------------------


def test_aurc_is_tie_averaged_not_order_dependent() -> None:
    # 4 samples at 0.9, 2 errors: any order is equally likely, risk(k) = 0.5 for every k
    for order in ([True, True, False, False], [False, False, True, True]):
        samples = [s2(i, pred=PQ if ok else CE, conf=0.9) for i, ok in enumerate(order)]
        assert aurc(samples) == pytest.approx(0.5)
        rc = risk_coverage(samples)
        assert rc is not None
        assert all(v == pytest.approx(0.5) for v in rc.values())


def test_tie_block_after_a_confident_sample() -> None:
    # top sample right at 0.95; a block of 2 at 0.5 with 1 error
    # errors(k): k=1 -> 0; k=2 -> 0.5; k=3 -> 1; AURC = (0 + 0.25 + 1/3) / 3
    samples = [s2(1, conf=0.95), s2(2, conf=0.5), s2(3, pred=CE, conf=0.5)]
    assert aurc(samples) == pytest.approx((0 + 0.25 + 1 / 3) / 3)


def test_hit_at_1_packed_string_cannot_hide_behind_rank_one() -> None:
    # one string packs 6 citations; the gold one is 5th: not a Hit@1 or Hit@3 (it was before)
    packed = ["a", "b", "c", "d", "gold", "f"]
    s = T3Sample(
        "crl-1#g1",
        "crl-1",
        "fam-1",
        0,
        frozenset({"gold"}),
        frozenset(),
        (tuple(packed),),
        (),
        1,
        0,
        0,
    )
    assert hit_at_k(s, 1) is False
    assert hit_at_k(s, 3) is False
    assert hit_at_k(s, 5) is True
    # across strings the order continues: second string's first citation is rank 3
    s2_ = T3Sample(
        "crl-1#g1",
        "crl-1",
        "fam-1",
        0,
        frozenset({"gold"}),
        frozenset(),
        (("a", "b"), ("gold",)),
        (),
        2,
        0,
        0,
    )
    assert hit_at_k(s2_, 2) is False
    assert hit_at_k(s2_, 3) is True


def test_request_coverage_is_per_matched_pair_not_per_letter() -> None:
    gold = _gold_letter()  # R1 belongs to deficiency 1, R2 to deficiency 2
    # deficiency 1's prediction carries R2's wording and vice versa: per letter both would be
    # covered; per matched pair neither is.
    out = ExtractionOutput.model_validate(
        {
            "deficiencies": [
                {"quote": Q1, "summary": "s", "fda_requests": [R2]},
                {"quote": Q2, "summary": "s", "fda_requests": [R1]},
            ]
        }
    )
    sample = t1_sample(gold, "f", 0, TEXT, out)
    assert sample.n_match == 2
    assert request_coverage([sample]) == 0.0


def test_request_tokens_ignore_punctuation() -> None:
    gold = _gold_letter()
    out = ExtractionOutput.model_validate(
        {
            "deficiencies": [
                {"quote": Q1, "summary": "s", "fda_requests": ["Provide twelve months, of data!"]}
            ]
        }
    )
    # "data." vs "data!" and "months," would differ under whitespace-only tokens
    assert request_coverage([t1_sample(gold, "f", 0, TEXT, out)]) == 0.5


def test_rq4_buckets_by_correct_trials_hand_computed() -> None:
    def it(n: int, correct: str, labels: str) -> Rq4Item:
        return Rq4Item(f"i{n}", f"f{n}", False, tuple(c == "T" for c in correct), tuple(labels))

    items = [it(1, "TTT", "xxx"), it(2, "TTT", "xxy"), it(3, "TFT", "xyx"), it(4, "FFF", "abc")]
    assert rq4_buckets(items) == [
        (0, 1, 0.0),
        (1, 0, None),
        (2, 1, pytest.approx(1 / 3)),
        (3, 2, pytest.approx((1 + 1 / 3) / 2)),
    ]


def test_trial_count_is_distinct_trial_ids_present(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache")
    recs = [_record("crl-a#g1", 0, _t23()), _record("crl-a#g1", 2, _t23())]
    for r in recs:
        cache.put(r)
    complete, k, gaps = rq4_groups(recs, cache)
    assert k == 2  # ids {0, 2}: two trials, not max id + 1
    assert len(complete) == 1
    assert gaps == []


def test_report_has_rq4_bucket_table_and_answered_fraction(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    golds, letters, cache, t1, t23 = _world(tmp_path)
    report = render_score(_setup(), golds, letters, t1, t23, cache, real_catalogs, n_resamples=20)
    assert "| 2 of 2 | 4 | 1.000 |" in report
    assert "| 0 of 2 | 0 | n/a |" in report
    assert "answered fraction 1.000 of 8 readable samples" in report
    assert "ranks resolved citations in order" in report
    assert "95% CI" in report.split("complete-group samples:")[1]


# --- final-review fixes --------------------------------------------------------------------


def _score_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    catalogs: Catalogs,
    extra: Sequence[RunRecord] = (),
    *,
    schema_for: Mapping[tuple[str, int], str] | None = None,
    trials: int | None = None,
) -> str:
    """``run_score`` over synthetic gold and a synthetic cache (loaders patched, no data/)."""
    from types import SimpleNamespace

    import crl_bench.evaluation.score as sc
    from crl_bench.prompts import load_prompt

    golds = [_gold_letter("crl-a"), _gold_letter("crl-b")]
    letter = SimpleNamespace(
        letter=SimpleNamespace(text=TEXT), letter_date=date(2020, 1, 1), text_sha256="a" * 64
    )

    class _Rec:
        @staticmethod
        def model_validate_json(line: str) -> SimpleNamespace:
            return SimpleNamespace(
                letter_id=line, family_id=f"fam-{line[-1]}", source_archive="approved"
            )

    manifest = tmp_path / "manifests"
    manifest.mkdir(parents=True, exist_ok=True)
    (manifest / "openfda-crl-2026-10-05.jsonl").write_text("crl-a\ncrl-b\n", "utf-8")
    monkeypatch.setattr(sc, "LetterRecord", _Rec)
    monkeypatch.setattr(sc, "load_gold", lambda *a, **k: golds)
    monkeypatch.setattr(
        sc, "committed_text_hashes", lambda *a, **k: {g.letter_id: "a" * 64 for g in golds}
    )
    monkeypatch.setattr(sc, "load_canonical", lambda *a, **k: {g.letter_id: letter for g in golds})
    t1p, t23p = load_prompt("t1_extraction.v2"), load_prompt("t2t3_classify_map_closed.v1")
    cache = ResponseCache(tmp_path / "runs" / "cache")
    schema_for = schema_for or {}
    t1_out: dict[str, object] = {
        "deficiencies": [
            {"quote": Q1, "summary": "s", "fda_requests": [R1]},
            {"quote": Q2, "summary": "s", "fda_requests": [R2]},
        ],
        "abstain_reason": None,
    }
    recs: list[RunRecord] = []
    for g in golds:
        for t in (0, 1):
            recs.append(
                _record(
                    g.letter_id,
                    t,
                    t1_out,
                    task=Task.T1_EXTRACTION,
                    fields={"letter_text": TEXT},
                    prompt_sha=t1p.sha256,
                )
            )
            for i, (q, cat) in enumerate(
                ((Q1, "product_quality"), (Q2, "facility_inspections")), 1
            ):
                item = f"{g.letter_id}#g{i}"
                recs.append(
                    _record(
                        item,
                        t,
                        _t23(cat, 0.9),
                        fields={"deficiency_text": q},
                        prompt_sha=t23p.sha256,
                        schema_sha=schema_for.get((item, t), SCHEMA_SHA),
                    )
                )
    for r in (*recs, *extra):
        cache.put(r)
    return sc.run_score(
        gold_version="v1",
        split="test",
        model="fake",
        model_version=None,
        condition=Condition.CLOSED_BOOK,
        t1_prompt="t1_extraction.v2",
        t23_prompt="t2t3_classify_map_closed.v1",
        trials=trials,
        headline=None,
        gold_dir=tmp_path / "gold",
        manifest_dir=manifest,
        interim_dir=tmp_path / "interim",
        catalog_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        export="2026-10-05",
        catalogs=catalogs,
        n_resamples=20,
        tag_exists=lambda _t: True,
    )


def test_score_ignores_stale_cached_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    from crl_bench.prompts import load_prompt

    clean = _score_world(tmp_path / "clean", monkeypatch, real_catalogs)
    t23p = load_prompt("t2t3_classify_map_closed.v1")
    # records cached when crl-a#g1 was another deficiency (input = Q2's quote), wrong label
    stale = [
        _record(
            "crl-a#g1",
            t,
            _t23("labeling", 0.95),
            fields={"deficiency_text": Q2},
            prompt_sha=t23p.sha256,
        )
        for t in (0, 1, 2)
    ]
    dirty = _score_world(tmp_path / "dirty", monkeypatch, real_catalogs, stale)
    assert "- excluded stale records: 0" in clean
    assert "- excluded stale records: 3" in dirty
    assert dirty.replace("records: 3", "records: 0") == clean


def test_score_refuses_several_output_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    with pytest.raises(ScoreError, match="several output schemas") as e:
        _score_world(tmp_path, monkeypatch, real_catalogs, schema_for={("crl-a#g1", 1): "9" * 64})
    assert "9" * 64 in str(e.value)
    assert "\n" not in str(e.value)


def test_select_records_refuses_duplicate_item_trial_pairs() -> None:
    a = _record("crl-a#g1", 0, _t23())
    b = _record("crl-a#g1", 0, _t23(), temperature=0.7).model_copy(
        update={"key": a.key.model_copy(update={"params": {**a.key.params, "seed": 999}})}
    )
    with pytest.raises(ScoreError, match="several cached records"):
        select_records(
            [a, b],
            model="fake",
            model_version=None,
            task=Task.T2_CLASSIFICATION,
            condition=Condition.CLOSED_BOOK,
            prompt_sha256=T23_SHA,
            item_ids={"crl-a#g1"},
        )


def test_cli_prompt_errors_are_one_line_without_a_traceback(tmp_path: Path) -> None:
    pilot_sel = REPO / "data" / "manifests" / "pilot-selection-2026-10-05.json"
    commands = [
        ["score", "--gold", "v1", "--split", "dev", "--model", "m", "--t1-prompt", "nope"],
        ["pilot", "--offline", "--t1-prompt", "nope", "--runs-dir", str(tmp_path)],
        [
            "runs",
            "missing",
            "--pilot",
            str(pilot_sel),
            "--model",
            "m",
            "--t1-prompt",
            "nope",
            "--runs-dir",
            str(tmp_path),
        ],
    ]
    for args in commands:
        extra = ["--out", str(tmp_path / "o.md")] if args[0] == "score" else []
        res = CliRunner().invoke(app, [*args, *extra])
        assert res.exit_code == 1, (args, res.output)
        assert "must end in a version" in res.output
        assert "Traceback" not in res.output
        assert len(res.output.strip().splitlines()) == 1


def test_cli_missing_gold_and_prompt_name_their_producers(tmp_path: Path) -> None:
    base = ["score", "--split", "test", "--model", "m", "--out", str(tmp_path / "o.md")]
    res = CliRunner().invoke(app, [*base, "--gold", "v9"])
    assert res.exit_code == 1
    assert "crl-bench gold freeze" in res.output
    assert "the command that makes it" not in res.output
    res = CliRunner().invoke(app, [*base, "--gold", "v9", "--t1-prompt", "nope.v9"])
    assert res.exit_code == 1
    assert "unknown prompt 'nope.v9': no prompts/nope.v9.md" in res.output
    assert "restored with git" in res.output
    assert len(res.output.strip().splitlines()) == 1


# --- H4 exposure proxy (D-020) --------------------------------------------------------------


def _t2s(letter: str, family: str, correct: bool, trial: int = 0) -> T2Sample:
    return T2Sample(
        f"{letter}#g1", letter, family, trial, Category.PRODUCT_QUALITY, None, False,
        True, False, Category.PRODUCT_QUALITY if correct else Category.FACILITY_INSPECTIONS,
        None, 0.9,
    )  # fmt: skip


def _h4_rows(samples: list[T2Sample], archives: Mapping[str, SourceArchive | None]) -> list[str]:
    out = _h4_section([], samples, archives, 200)
    return [r for r in out if r.startswith("| T2 accuracy")]


A, U = SourceArchive.APPROVED, SourceArchive.UNAPPROVED


def test_h4_section_hand_computed_strata_and_difference() -> None:
    # approved: f1 {a1 ok, a2 ok}, f2 {a3 wrong} -> 2/3; unapproved: f3 {u1 ok, u2 wrong} -> 1/2
    samples = [
        _t2s("a1", "f1", True), _t2s("a2", "f1", True), _t2s("a3", "f2", False),
        _t2s("u1", "f3", True), _t2s("u2", "f3", False),
    ]  # fmt: skip
    arch = {"a1": A, "a2": A, "a3": A, "u1": U, "u2": U}
    (row,) = _h4_rows(samples, arch)
    assert "n = 3 (3 samples): 0.667" in row
    assert "n = 2 (2 samples): 0.500" in row
    assert "0.167, 95% CI" in row  # 2/3 - 1/2
    text = "\n".join(_h4_section([], samples, arch, 50))
    assert "H4 exposure proxy (approved vs unapproved archive)" in text
    assert "exposure proxy, not a contamination test" in text
    assert "differ in content" in text


def test_h4_empty_stratum_is_na() -> None:
    samples = [_t2s("a1", "f1", True), _t2s("a2", "f2", False)]
    (row,) = _h4_rows(samples, {"a1": A, "a2": A})
    assert "n/a (no samples)" in row
    assert row.endswith("n/a (a stratum is empty or the metric is undefined there) |")
    (row2,) = _h4_rows(samples, {"a1": None, "a2": None})  # unknown archive: nothing stratified
    assert row2.count("n/a (no samples)") == 2


def test_h4_difference_ci_is_a_joint_family_resample() -> None:
    # Two families, each spanning both archives. In family X approved is right and unapproved
    # wrong (diff +1); in family Y the reverse (diff -1). A joint resample draws whole families,
    # so the difference is +1 ({X,X}), -1 ({Y,Y}) or 0 (mixed) per resample, and the row's CI
    # must equal the CI of the jointly resampled difference computed independently here.
    samples = [
        _t2s("xa", "X", True), _t2s("xu", "X", False),
        _t2s("ya", "Y", False), _t2s("yu", "Y", True),
    ]  # fmt: skip
    arch = {"xa": A, "xu": U, "ya": A, "yu": U}
    both = list(samples)

    def diff(s: list[T2Sample]) -> float | None:
        a = accuracy([x for x in s if arch[x.letter_id] is A])
        u = accuracy([x for x in s if arch[x.letter_id] is U])
        return None if a is None or u is None else a - u

    ci = cluster_bootstrap(_clusters(both, lambda x: x.family), diff, n_resamples=200)
    (row,) = _h4_rows(samples, arch)
    assert f"0.000, 95% CI {fmt_ci(ci)}" in row  # point estimate 1/2 - 1/2
    assert (ci.lo, ci.hi) == (-1.0, 1.0)  # {X,X} -> +1, {Y,Y} -> -1, mixed -> 0
    assert ci.n_clusters == 2  # families drawn jointly, not 1 + 1 per stratum
