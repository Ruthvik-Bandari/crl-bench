"""T4 scoring without gold plans: hand-computed rates, current-cell selection and the report."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import crl_bench.evaluation.t4 as t4
from crl_bench.cli import app
from crl_bench.evaluation.score import ScoreError
from crl_bench.hashing import sha256_text
from crl_bench.retrieval import ChunkStore
from crl_bench.runs.matrix import ResolvedLetters
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    ActionBasis,
    Condition,
    PlanAction,
    PlanStatus,
    RemediationOutput,
)
from crl_bench.verification.base import FakeVerifier
from crl_bench.verification.run import verify_matrix
from crl_bench.verification.support import (
    VerifierCache,
    premise_of,
    read_index,
    score_plan,
)
from tests.unit.test_execute import LETTERS, _cfg, _gold_with_requests
from tests.unit.test_verify_run import VERSIONS, _setup, _t4_reply

REPO = Path(__file__).resolve().parents[2]
P1, P2, PX = "g-a#body#0", "g-b#body#0", "g-x#body#0"
TEXTS = {P1: "Alpha passage text.", P2: "Beta passage text."}
CTX = [P1, P2]


def _act(text: str, basis: ActionBasis, ids: list[str], addr: list[int]) -> PlanAction:
    return PlanAction(action=text, basis=basis, citation_ids=ids, addresses_requests=addr)


def _plan(*actions: PlanAction, status: PlanStatus = PlanStatus.SUPPORTED) -> RemediationOutput:
    return RemediationOutput(status=status, actions=list(actions))


def _abstain() -> RemediationOutput:
    return RemediationOutput(status=PlanStatus.ABSTAIN, abstain_reason="redacted")


def _support(out: RemediationOutput, table: dict[tuple[str, str], float], tmp: Path) -> Any:
    fake = FakeVerifier({(premise_of(TEXTS[p]), c): v for (p, c), v in table.items()})
    return score_plan(out, CTX, lambda pid: TEXTS[pid], fake, VerifierCache(tmp))


def _sample(
    item: str, cond: Condition, out: RemediationOutput | None, *, family: str = "f1",
    inputs: str = "g", n_req: int = 3, trial: int = 0, status: str = "ok", repaired: bool = False,
    unreadable: bool | None = None, support: Any = None, ctx: tuple[str, ...] = (),
    gold_in: frozenset[str] | None = None, inserted: frozenset[str] = frozenset(),
) -> t4.T4Sample:  # fmt: skip
    return t4.T4Sample(
        item, family, inputs, cond, trial, status, repaired, out, n_req,  # type: ignore[arg-type]
        unreadable, frozenset(ctx), gold_in, inserted, support,
    )  # fmt: skip


RUN, SUB, THINK = "Run study X.", "Submit data.", "Think about it."
PLAN = _plan(
    _act(RUN, ActionBasis.FDA_EXPLICIT, [P1], [0, 5]),
    _act(SUB, ActionBasis.GUIDANCE_SUPPORTED, [P2, PX], [1]),
    _act(THINK, ActionBasis.MODEL_INFERENCE, [], []),
)
SCORES = {(P1, RUN): 0.9, (P2, SUB): 0.4}


@pytest.fixture
def rag_sample(tmp_path: Path) -> t4.T4Sample:
    sup = _support(PLAN, SCORES, tmp_path / "v")
    return _sample("L1#g1", Condition.RETRIEVAL, PLAN, support=sup, ctx=(P1, P2))


def test_supported_share_cited_only_precision_and_mixed_at_tau_half(
    rag_sample: t4.T4Sample,
) -> None:
    ss = [rag_sample]
    assert t4.make_supported_share(0.5)(ss) == pytest.approx(1 / 3)  # a0 only
    assert t4.make_supported_share(0.5, cited_only=True)(ss) == pytest.approx(1 / 2)
    assert t4.make_citation_precision(0.5)(ss) == pytest.approx(1 / 3)  # P1 good; P2, PX not
    assert t4.mixed_actions(ss) == 1
    by_basis = t4.make_supported_share(0.5, basis=ActionBasis.FDA_EXPLICIT)(ss)
    assert by_basis == 1.0
    assert t4.make_supported_share(0.5, basis=ActionBasis.MODEL_INFERENCE)(ss) == 0.0


def test_lowering_tau_supports_the_score_it_clears(rag_sample: t4.T4Sample) -> None:
    ss = [rag_sample]
    assert t4.make_supported_share(0.3)(ss) == pytest.approx(2 / 3)
    assert t4.make_citation_precision(0.3)(ss) == pytest.approx(2 / 3)  # P1, P2 of 3 cited ids
    assert t4.make_supported_share(0.95)(ss) == 0.0


def test_out_of_context_ids_are_imprecise_and_uncited_actions_unsupported(
    rag_sample: t4.T4Sample,
) -> None:
    ss = [rag_sample]
    # at tau 0.0 every in-context pair is "good": 2 of 3 pairs, the out-of-context id never is
    assert t4.make_citation_precision(0.0)(ss) == pytest.approx(2 / 3)
    assert t4.make_supported_share(0.0)(ss) == pytest.approx(2 / 3)  # the uncited action: no


def test_request_coverage_claimed_supported_and_unsupported_specificity(
    rag_sample: t4.T4Sample,
) -> None:
    ss = [rag_sample]
    assert t4.claimed_coverage(ss) == pytest.approx(2 / 3)  # requests 0 and 1 of 3; 5 is invalid
    assert t4.invalid_request_indexes(ss) == 1
    assert t4.make_supported_coverage(0.5)(ss) == pytest.approx(1 / 3)  # request 0 only
    assert t4.make_unsupported_specificity(0.5)(ss) == pytest.approx(2 / 3)  # a1 and a2 of 3


def test_structure_metrics() -> None:
    s = _sample("L1#g1", Condition.CLOSED_BOOK, PLAN)
    assert t4.actions_per_plan([s]) == 3
    assert t4.uncited_share([s]) == pytest.approx(1 / 3)


def test_closed_book_citation_ids_are_fabricated() -> None:
    other = _plan(_act("One.", ActionBasis.MODEL_INFERENCE, [], []))
    ss = [
        _sample("L1#g1", Condition.CLOSED_BOOK, PLAN),
        _sample("L1#g2", Condition.CLOSED_BOOK, other),
    ]
    assert t4.fabricated_action_rate(ss) == pytest.approx(2 / 4)  # a0 and a1 cite; 4 actions
    assert t4.fabricated_plan_rate(ss) == pytest.approx(1 / 2)


def test_abstention_precision_and_recall_on_unreadable_gold() -> None:
    ok = _plan(_act("Do.", ActionBasis.MODEL_INFERENCE, [], []))
    ss = [
        _sample("a#g1", Condition.CLOSED_BOOK, _abstain(), unreadable=True),
        _sample("a#g2", Condition.CLOSED_BOOK, _abstain(), unreadable=False),
        _sample("a#g3", Condition.CLOSED_BOOK, ok, unreadable=True),
        _sample("a#g4", Condition.CLOSED_BOOK, ok, unreadable=False),
    ]
    assert t4.abstention_precision(ss) == pytest.approx(1 / 2)
    assert t4.abstention_recall(ss) == pytest.approx(1 / 2)
    assert t4.abstention_rate(ss) == pytest.approx(1 / 2)


def test_schema_health_counts_failures_as_wrong() -> None:
    ok = _plan(_act("Do.", ActionBasis.MODEL_INFERENCE, [], []))
    ss = [
        _sample("a#g1", Condition.CLOSED_BOOK, ok),
        _sample("a#g2", Condition.CLOSED_BOOK, ok, repaired=True),
        _sample("a#g3", Condition.CLOSED_BOOK, None, status="format_failure"),
        _sample("a#g4", Condition.CLOSED_BOOK, None, status="refusal"),
    ]
    assert t4.first_attempt_pass(ss) == pytest.approx(1 / 4)
    assert t4.repaired_rate(ss) == pytest.approx(1 / 4)
    assert t4.format_failure_rate(ss) == pytest.approx(1 / 4)
    assert t4.refusal_rate(ss) == pytest.approx(1 / 4)


def test_citation_validity_gold_and_inserted_rates() -> None:
    cites_gold = _plan(_act("Do.", ActionBasis.GUIDANCE_SUPPORTED, [P1], []))
    cites_other = _plan(_act("Do.", ActionBasis.GUIDANCE_SUPPORTED, [P2], []))
    gold = frozenset({P1})
    ss = [
        _sample("a#g1", Condition.ORACLE, cites_gold, ctx=(P1, P2), gold_in=gold, inserted=gold),
        _sample("a#g2", Condition.ORACLE, cites_other, ctx=(P1, P2), gold_in=gold, inserted=gold),
        _sample("a#g3", Condition.ORACLE, cites_other, ctx=(P2,), gold_in=frozenset()),  # no gold
    ]
    assert t4.gold_cited_rate(ss) == pytest.approx(1 / 2)  # eligible: the first two
    assert t4.inserted_cited_rate(ss) == pytest.approx(1 / 2)
    assert t4.in_context_id_rate(ss) == 1.0
    stray = _plan(_act("Do.", ActionBasis.GUIDANCE_SUPPORTED, [P1, PX], []))
    one = [_sample("a#g1", Condition.RETRIEVAL, stray, ctx=(P1,))]
    assert t4.in_context_id_rate(one) == pytest.approx(1 / 2)
    assert t4.out_of_context_share(one) == 1.0


def test_h3_difference_is_oracle_minus_retrieval_on_items_in_both(tmp_path: Path) -> None:
    good = _plan(_act(RUN, ActionBasis.GUIDANCE_SUPPORTED, [P1], []))
    s_hi = _support(good, {(P1, RUN): 0.9}, tmp_path / "a")
    s_lo = _support(good, {(P1, RUN): 0.2}, tmp_path / "b")
    ss = [
        _sample("a#g1", Condition.ORACLE, good, support=s_hi, family="f1"),
        _sample("a#g1", Condition.RETRIEVAL, good, support=s_lo, family="f1"),
        _sample("b#g1", Condition.ORACLE, good, support=s_hi, family="f2"),  # only in oracle
    ]
    items = t4.paired_items(ss)
    assert [i.item_id for i in items] == ["a#g1"]
    diff = t4.h3_difference(t4.make_supported_share(0.5))(items)
    assert diff == pytest.approx(1.0 - 0.0)
    prec = t4.h3_difference(t4.make_citation_precision(0.5))(items)
    assert prec == pytest.approx(1.0)


def _info(**kw: Any) -> t4.ScoreInfo:
    base: dict[str, Any] = {
        "matrix": "m", "split": "dev", "model": "fake", "model_version": "v", "gold_label": "g",
        "tau": 0.5, "locked": False, "verifier_version": "ver", "scores_available": True,
    }  # fmt: skip
    return t4.ScoreInfo(**{**base, **kw})


def test_report_is_deterministic_text_free_and_banners(
    rag_sample: t4.T4Sample, tmp_path: Path
) -> None:
    ss = [rag_sample, _sample("L1#g1", Condition.CLOSED_BOOK, PLAN)]
    text = t4.render_t4_report(ss, _info(), n_resamples=50)
    assert text == t4.render_t4_report(ss, _info(), n_resamples=50)
    assert "DEV — not a headline result" in text
    assert t4.PROVISIONAL_BANNER in text
    for secret in (RUN, SUB, THINK, TEXTS[P1], "L1"):
        assert secret not in text
    assert not re.search(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d", text)
    assert "Threshold sensitivity" in text
    assert "| 0.3 |" in text
    locked = t4.render_t4_report(ss, _info(locked=True, tau=0.35), n_resamples=50)
    assert t4.PROVISIONAL_BANNER not in locked
    assert "(locked)" in locked
    assert "| 0.35 (locked) |" in locked


def test_without_verifier_scores_the_verifier_metrics_are_not_evaluated(
    rag_sample: t4.T4Sample,
) -> None:
    bare = t4.render_t4_report(
        [_sample("L1#g1", Condition.RETRIEVAL, PLAN, ctx=(P1, P2))],
        _info(scores_available=False, verifier_version=None), n_resamples=20,
    )  # fmt: skip
    assert bare.count(t4.NOT_EVALUATED) >= 3  # the group, H3 and the sensitivity table
    assert "share of supported steps" not in bare


def test_an_empty_run_renders() -> None:
    text = t4.render_t4_report([], _info(scores_available=False), n_resamples=10)
    assert "# T4 remediation score" in text


def _lock_dict(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "devset": "v1", "tau": 0.42, "grid_step": 0.01, "verifier_version": "v",
        "config_sha256": "a" * 64, "devset_manifest_sha256": "b" * 64, "labels_sha256": "c" * 64,
        "n_units": 10, "n_supported": 5, "n_not_supported": 4, "n_unclear": 1,
        "bacc_at_tau": 0.9, "bacc_at_tau_ci": [0.8, 1.0], "bacc_at_0_5": 0.8,
        "bacc_at_0_5_ci": [0.7, 0.9], "n_families": 5, "kappa_r1_r2": 0.7, "n_overlap": 2,
        "labels_r2_sha256": "d" * 64,
    }  # fmt: skip
    return {**base, **kw}


def test_threshold_lock_loads_and_hand_typed_or_extended_locks_are_refused(
    tmp_path: Path,
) -> None:
    good = tmp_path / "lock.json"
    good.write_text(json.dumps(_lock_dict()))
    assert t4.load_lock(good).tau == 0.42
    for name, content in (
        ("three-key", {"tau": 0.5, "verifier_version": "v", "config_sha256": "a" * 64}),
        ("extra key", _lock_dict(extra=1)),
        ("bad tau", _lock_dict(tau=1.5)),
        ("no devset sha", {k: v for k, v in _lock_dict().items() if k != "devset_manifest_sha256"}),
    ):
        bad = tmp_path / f"{name}.json"
        bad.write_text(json.dumps(content))
        with pytest.raises(ScoreError, match="unreadable threshold lock"):
            t4.load_lock(bad)


def test_the_header_prints_the_lock_and_devset_shas(rag_sample: t4.T4Sample) -> None:
    text = t4.render_t4_report(
        [rag_sample],
        _info(
            locked=True,
            tau=0.4,
            lock_sha256="d" * 64,
            devset="v1",
            devset_manifest_sha256="b" * 64,
        ),
        n_resamples=20,
    )
    assert "threshold lock sha256 `" + "d" * 64 in text
    assert "manifest sha256 `" + "b" * 64 in text


# --- from the run cache ---------------------------------------------------------------------


def _collect(
    m: Any, store: RunStore, ctx: Any, cs: ChunkStore, golds: list[Any], index: Any
) -> t4.Collected:
    from crl_bench.prompts import load_prompt
    from crl_bench.runs.contexts import usable_bundles
    from crl_bench.runs.execute import plan_from_cache

    versions = {"fake": VERSIONS["fake"]}
    plan = plan_from_cache(m, LETTERS, store, versions, ctx, golds, cfgs={"fake": _cfg()})
    usable = usable_bundles(ctx, versions, load_prompt(m.prompts.T1).sha256)
    gold_defs = {f"{g.letter_id}#g{i}": d for g in golds for i, d in enumerate(g.deficiencies, 1)}
    return t4.collect_samples(
        plan=plan, store=store, model="fake", family_of={"L1": "fam"}, gold_defs=gold_defs,
        n_requests={"L1#g1": 1}, usable=usable, chunk_store=cs, doc_targets={}, index=index,
    )  # fmt: skip


def test_collect_reads_current_cells_scores_only_from_the_verifier_cache_and_excludes_stale(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    pid = bundle.passage_ids[0]
    m, store, resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(pid))
    cache = VerifierCache(tmp_path / "ver")
    fake = FakeVerifier({}, default=0.8)
    verify_matrix(
        m, resolved, store, ctx, cs, fake, cache,
        conditions=(Condition.RETRIEVAL,), versions=VERSIONS, cfgs={"fake": _cfg()}
    )  # fmt: skip
    calls = len(fake.calls)
    index = read_index(cache, fake.version, fake.config_sha256)
    got = _collect(m, store, ctx, cs, resolved.golds, index)
    assert len(fake.calls) == calls  # scoring reads the cache and calls no verifier
    assert (got.n_cells, got.n_missing, got.n_stale, got.n_unscored_plans) == (6, 0, 0, 0)
    rag = [s for s in got.samples if s.condition is Condition.RETRIEVAL]
    assert len(rag) == 3
    assert all(s.support is not None for s in rag)
    assert t4.make_supported_share(0.5)(rag) == pytest.approx(1 / 2)  # 1 cited+scored of 2 actions
    # the premise the verifier cached is exactly the one this scorer rebuilds from the store text
    text = cs.texts[cs.position[pid]]
    assert index.get(premise_of(text), "Run it.") is not None
    assert {r.premise_sha256 for r in cache.iter_records()} == {sha256_text(premise_of(text))}
    # without an index the RAG plans carry no support, and nothing is "unscored"
    bare = _collect(m, store, ctx, cs, resolved.golds, None)
    assert all(s.support is None for s in bare.samples)
    # an index of another verifier version has none of the pairs: the plans are counted unscored
    other = _collect(m, store, ctx, cs, resolved.golds, read_index(cache, "other", "0" * 64))
    assert other.n_unscored_plans == 3
    assert all(s.support is None for s in other.samples)


def test_a_stale_t4_record_is_excluded_and_counted(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m, store, _resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(bundle.passage_ids[0]))
    other = [_gold_with_requests("A different request.")]
    got = _collect(m, store, ctx, cs, other, None)
    assert got.samples == []
    assert got.n_stale == 6  # 2 conditions x 3 trials of records made from other inputs
    assert got.n_missing == 6


def test_unscored_plans_are_counted_when_a_pair_is_missing(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m, store, resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(bundle.passage_ids[0]))
    cache = VerifierCache(tmp_path / "ver")
    fake = FakeVerifier({})
    # one unrelated score only, under the same version: every plan lacks its needed pairs
    score_plan(
        RemediationOutput(
            status=PlanStatus.SUPPORTED,
            actions=[PlanAction(action="Unrelated.", basis=ActionBasis.GUIDANCE_SUPPORTED,
                                citation_ids=[bundle.passage_ids[0]],
                                addresses_requests=[])],
        ),
        bundle.passage_ids, lambda c: cs.texts[cs.position[c]], fake, cache,
    )  # fmt: skip
    index = read_index(cache, fake.version, fake.config_sha256)
    got = _collect(m, store, ctx, cs, resolved.golds, index)
    assert got.n_unscored_plans == 3
    rag = [s for s in got.samples if s.condition is Condition.RETRIEVAL]
    assert all(s.support is None for s in rag)


# --- gates ----------------------------------------------------------------------------------


def test_a_test_split_matrix_is_refused_before_anything_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the real repo is frozen and tagged since D-025: simulate the pre-freeze state
    monkeypatch.setattr("crl_bench.cli.git_tag_exists", lambda _t: False)
    res = CliRunner().invoke(
        app,
        ["score", "remediation", "--matrix", "test-t4", "--model", "ollama-crl-qwen2.5-14b-32k"],
    )
    assert res.exit_code != 0
    assert "refused" in res.output


def test_a_test_score_needs_the_lock_after_the_c2_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(t4, "resolve_letters", lambda *a, **k: ResolvedLetters([], []))
    with pytest.raises(ScoreError, match="threshold-lock"):
        t4.run_score_remediation(
            matrix="test-t4", model="ollama-crl-qwen2.5-14b-32k", lock=None,
            matrix_path=REPO / "configs" / "runs.yaml", runs_dir=tmp_path,
            manifest_dir=Path("data/manifests"), gold_dir=Path("data/gold"),
            contexts_dir=tmp_path, corpus_dir=tmp_path,
            retrieval_config=REPO / "configs" / "retrieval.yaml", export="2026-10-05",
            tag_exists=lambda _t: True, cfgs={"fake": _cfg()}
        )  # fmt: skip


def test_a_test_report_goes_only_to_an_ignored_path(tmp_path: Path) -> None:
    from crl_bench.runs.report import UnignoredOutputError

    assert t4.default_out_path("test", "m", "x") == Path("runs/reports/score-t4-m-x.md")
    assert t4.default_out_path("dev", "m", "x") == Path("reports/score-t4-m-x.md")
    with pytest.raises(UnignoredOutputError):
        t4.write_t4_report("x", tmp_path / "r.md", "test", is_ignored=lambda _p: False)
    t4.write_t4_report("x", tmp_path / "r.md", "dev")
    assert (tmp_path / "r.md").read_text() == "x"


def test_unknown_model_and_non_t4_matrix_are_refused() -> None:
    res = CliRunner().invoke(
        app, ["score", "remediation", "--matrix", "smoke-dev-t4", "--model", "nope"]
    )
    assert res.exit_code != 0
    assert "not in matrix" in res.output
    res = CliRunner().invoke(app, ["score", "remediation", "--matrix", "smoke-dev",
                                   "--model", "ollama-crl-qwen2.5-14b-16k"])  # fmt: skip
    assert res.exit_code != 0
    assert "no T4 task" in res.output


def test_coverage_and_specificity_lines_sit_under_the_exploratory_heading(
    rag_sample: t4.T4Sample,
) -> None:
    ss = [rag_sample, _sample("L1#g1", Condition.CLOSED_BOOK, PLAN)]
    for scores in (True, False):
        text = t4.render_t4_report(ss, _info(scores_available=scores), n_resamples=20)
        heading = None
        seen = 0
        for line in text.splitlines():
            if line.endswith(":") and not line.startswith("-"):
                heading = line
            if ("coverage" in line.lower() and line.startswith("- ")) or "specificity" in line:
                assert heading is not None
                assert t4.EXPLORATORY in heading, (heading, line)
                seen += 1
        assert seen >= 3  # claimed (both groups) and the supported/specificity lines


def test_a_two_claim_two_passage_action_scores_min_over_claims_per_pair(tmp_path: Path) -> None:
    c1, c2 = "First claim.", "Second claim."
    plan = _plan(_act(f"{c1} {c2}", ActionBasis.GUIDANCE_SUPPORTED, [P1, P2], []))
    table = {(P1, c1): 0.9, (P1, c2): 0.2, (P2, c1): 0.8, (P2, c2): 0.7}
    ss = [
        _sample("L1#g1", Condition.RETRIEVAL, plan, support=_support(plan, table, tmp_path / "v"))
    ]
    # step score: claim 1 = max(0.9, 0.8), claim 2 = max(0.2, 0.7); min = 0.7 -> supported
    assert t4.make_supported_share(0.5)(ss) == 1.0
    # pair scores: P1 = min(0.9, 0.2) = 0.2, P2 = min(0.8, 0.7) = 0.7: one of two pairs
    # (ALCE's joint-support clause is dropped, so P1 and P2 are not credited together)
    assert t4.make_citation_precision(0.5)(ss) == pytest.approx(1 / 2)
    assert t4.make_citation_precision(0.2)(ss) == 1.0


def test_only_scores_of_the_selected_verifier_are_used_and_the_rest_counted(
    tmp_path: Path,
) -> None:
    out = _plan(_act(RUN, ActionBasis.GUIDANCE_SUPPORTED, [P1], []))
    cache = VerifierCache(tmp_path / "v")
    a = FakeVerifier({}, default=0.9)
    b = FakeVerifier({}, default=0.1, chunk_words=400)  # another config sha: another splitter
    for v in (a, b):
        score_plan(out, CTX, lambda pid: TEXTS[pid], v, cache)
    index, other = t4.select_scores(cache, a.version, a.config_sha256)
    assert (len(index), other) == (1, 1)
    assert index.get(premise_of(TEXTS[P1]), RUN) is not None
    assert index.get(premise_of(TEXTS[P1]), RUN).score == 0.9  # type: ignore[union-attr]


def test_a_test_score_needs_the_real_dev_set_lock(tmp_path: Path) -> None:
    from crl_bench.hashing import sha256_file
    from crl_bench.schemas import ThresholdLock

    man = tmp_path / "verifier-devset-v1.json"
    man.write_text("{}")
    sheet = tmp_path / "verifier-dev-labels-v1-R1.csv"
    sheet.write_text("unit_id,label,rule\n")
    ok = ThresholdLock.model_validate(
        _lock_dict(
            n_units=200, devset_manifest_sha256=sha256_file(man), labels_sha256=sha256_file(sheet)
        )
    )
    assert t4.require_release_lock(ok, tmp_path, tmp_path) == ok
    with pytest.raises(ScoreError, match="needs --threshold-lock"):
        t4.require_release_lock(None, tmp_path, tmp_path)
    smoke = ok.model_copy(update={"devset": "v1-smoke"})
    with pytest.raises(ScoreError, match="full dev set v1"):
        t4.require_release_lock(smoke, tmp_path, tmp_path)
    small = ok.model_copy(update={"n_units": 199})
    with pytest.raises(ScoreError, match="at least 200"):
        t4.require_release_lock(small, tmp_path, tmp_path)
    changed = ok.model_copy(update={"devset_manifest_sha256": "e" * 64})
    with pytest.raises(ScoreError, match="manifest sha256 does not match"):
        t4.require_release_lock(changed, tmp_path, tmp_path)
    sheet.write_text("unit_id,label,rule\nU001,supported,V1\n")  # R1 sheet edited after the lock
    with pytest.raises(ScoreError, match="R1 label sheet sha256 does not match"):
        t4.require_release_lock(ok, tmp_path, tmp_path)
    sheet.unlink()
    with pytest.raises(ScoreError, match="R1 label sheet sha256 does not match"):
        t4.require_release_lock(ok, tmp_path, tmp_path)
    man.unlink()
    with pytest.raises(ScoreError, match="manifest sha256 does not match"):
        t4.require_release_lock(ok, tmp_path, tmp_path)


def test_a_lock_of_another_dev_set_reads_as_a_practice_lock_not_locked(
    rag_sample: t4.T4Sample,
) -> None:
    release = t4.render_t4_report(
        [rag_sample], _info(locked=True, tau=0.4, devset="v1"), n_resamples=10
    )
    assert "tau 0.4 (locked)" in release
    assert "| 0.4 (locked) |" in release
    practice = t4.render_t4_report(
        [rag_sample], _info(locked=True, tau=0.4, devset="v1-smoke"), n_resamples=10
    )
    assert "(practice lock: v1-smoke)" in practice
    assert "(locked)" not in practice
    assert "| 0.4 (practice lock) |" in practice


def test_score_remediation_reports_typed_errors_in_one_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crl_bench.cli as cli_mod
    from crl_bench.evaluation.audit import AuditError  # noqa: F401
    from crl_bench.verification.base import VerifierConfigError
    from crl_bench.verification.devset import DevsetError

    for exc in (VerifierConfigError("bad config"), DevsetError("bad dev set")):

        def boom(*_a: Any, _e: Exception = exc, **_k: Any) -> Any:
            raise _e

        monkeypatch.setattr(cli_mod, "run_score_remediation", boom)
        res = CliRunner().invoke(app, ["score", "remediation", "--matrix", "m", "--model", "x"])
        assert res.exit_code == 1
        assert str(exc) in res.output
        assert "Traceback" not in res.output
