"""The verifier core: claim splitting, the cache, and plan scoring (FakeVerifier only)."""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from crl_bench.hashing import sha256_text
from crl_bench.prompts import neutralize, passages_block
from crl_bench.runs.cache import CacheError
from crl_bench.runs.contexts import git_ignored
from crl_bench.schemas import (
    ActionBasis,
    PlanAction,
    PlanStatus,
    RemediationOutput,
    SupportScoreRecord,
    VerifierConfig,
)
from crl_bench.verification.base import (
    FakeVerifier,
    PairScore,
    VerifierConfigError,
    load_verifier_config,
    verifier_config_sha256,
    verifier_version,
)
from crl_bench.verification.chunking import minicheck_chunks, split_sentences
from crl_bench.verification.claims import split_claims
from crl_bench.verification.support import (
    VerifierCache,
    premise_of,
    score_key,
    score_plan,
)

REPO = Path(__file__).resolve().parents[2]
P1, P2, P3 = "g-a#body#0", "g-b#body#0", "g-c#body#0"
TEXTS = {P1: "Stability data support the claim.", P2: "Another passage.", P3: "Unused passage."}


def _text(pid: str) -> str:
    return TEXTS[pid]


def _plan(*actions: PlanAction) -> RemediationOutput:
    return RemediationOutput(status=PlanStatus.SUPPORTED, actions=list(actions))


def _act(text: str, *ids: str) -> PlanAction:
    return PlanAction(
        action=text,
        basis=ActionBasis.MODEL_INFERENCE,
        citation_ids=list(ids),
        addresses_requests=[],
    )


# --- the splitter ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "claims"),
    [
        ("Run the study. Submit the report.", ["Run the study.", "Submit the report."]),
        ("Run the study; Submit the report", ["Run the study;", "Submit the report"]),
        ("Is it done? Yes! Then (b) (4) stays.", ["Is it done?", "Yes!", "Then (b) (4) stays."]),
        ("Follow e.g. the U.S. rules, i.e. 21 CFR 211.166 No. 5 applies.",
         ["Follow e.g. the U.S. rules, i.e. 21 CFR 211.166 No. 5 applies."]),
        ("Ask Dr. Smith vs. Jones et al. Then act.",
         ["Ask Dr. Smith vs. Jones et al. Then act."]),
        ("Use 0.5 mg and 211.166 limits. Report it.",
         ["Use 0.5 mg and 211.166 limits.", "Report it."]),
        ("Keep the (b) (4) redaction. (b) (4) follows.",
         ["Keep the (b) (4) redaction.", "(b) (4) follows."]),
        ("  one\n\ttwo  ", ["one two"]),
        ("", []),
    ],
)  # fmt: skip
def test_split_claims(action: str, claims: list[str]) -> None:
    assert split_claims(action) == claims


def test_a_piece_without_letters_is_merged_not_dropped_and_never_empty() -> None:
    assert split_claims("Do it. (1)") == ["Do it. (1)"]
    assert split_claims("123 456") == ["123 456"]
    assert split_claims("(1) Do it.") == ["(1) Do it."]


@given(st.text(alphabet="Ab c.;!?()\n1", max_size=60))
def test_joined_claims_reproduce_the_normalized_action(action: str) -> None:
    claims = split_claims(action)
    assert " ".join(claims) == " ".join(action.split())
    assert bool(claims) == bool(action.split())
    if any(ch.isalpha() for ch in action):
        assert all(any(ch.isalpha() for ch in c) for c in claims)


# --- config and fake ---------------------------------------------------------------------------


def test_committed_config_loads_and_hashes_the_scoring_fields_only() -> None:
    cfg, file_sha = load_verifier_config(REPO / "configs" / "verifier.yaml")
    assert cfg.model == "lytang/MiniCheck-Flan-T5-Large"
    assert cfg.revision == "96eafd01cee2d16cf81aaa2fb226b14f422a37b3"
    assert cfg.weights_sha256.startswith("41291881")
    assert len(file_sha) == 64
    assert verifier_version(cfg) == (
        f"{cfg.model}@{cfg.revision}#{cfg.weights_sha256[:12]}+rule-v1"
    )
    base = verifier_config_sha256(cfg)
    assert verifier_config_sha256(cfg.model_copy(update={"batch": 1, "device": "cpu"})) == base
    assert verifier_config_sha256(cfg.model_copy(update={"chunk_words": 400})) != base


def test_bad_config_is_a_typed_error(tmp_path: Path) -> None:
    bad = tmp_path / "v.yaml"
    bad.write_text("model: x\nrevision: nothex\n")
    with pytest.raises(VerifierConfigError, match="revision"):
        load_verifier_config(bad)
    with pytest.raises(ValueError, match="chunk_words"):
        VerifierConfig.model_validate({**_cfg_dict(), "chunk_words": 0})


def _cfg_dict() -> dict[str, object]:
    cfg, _ = load_verifier_config(REPO / "configs" / "verifier.yaml")
    return cfg.model_dump()


def test_fake_verifier_uses_the_table_then_the_default_and_records_calls() -> None:
    fake = FakeVerifier({("p", "c"): 0.7}, default=0.1)
    assert fake.score([("p", "c"), ("q", "c")]) == [PairScore(0.7), PairScore(0.1)]
    assert fake.calls == [("p", "c"), ("q", "c")]


# --- plan scoring ------------------------------------------------------------------------------


def test_claim_score_is_the_max_over_passages_and_step_score_the_min_over_claims(
    tmp_path: Path,
) -> None:
    c1, c2 = "Run the study.", "Submit the report."
    pr1, pr2 = premise_of(TEXTS[P1]), premise_of(TEXTS[P2])
    fake = FakeVerifier({(pr1, c1): 0.9, (pr2, c1): 0.4, (pr1, c2): 0.3, (pr2, c2): 0.8})
    out = _plan(_act(f"{c1} {c2}", P1, P2))
    res = score_plan(out, [P1, P2, P3], _text, fake, VerifierCache(tmp_path / "v"))
    (act,) = res.actions
    assert [c.claim for c in act.claims] == [c1, c2]
    assert act.claims[0].passage_scores == {P1: 0.9, P2: 0.4}
    assert [c.score for c in act.claims] == [0.9, 0.8]
    assert act.score == 0.8
    assert not act.uncited
    assert not act.out_of_context_only
    assert (res.n_new, res.n_cached) == (4, 0)


def test_uncited_and_out_of_context_ids_get_no_score(tmp_path: Path) -> None:
    fake = FakeVerifier({}, default=0.5)
    out = _plan(
        _act("No citation here."),
        _act("Only outside.", "g-x#body#0"),
        _act("Mixed.", P1, "g-x#body#0"),
    )
    res = score_plan(out, [P1], _text, fake, VerifierCache(tmp_path / "v"))
    none, outside, mixed = res.actions
    assert none.uncited
    assert none.score is None
    assert not outside.uncited
    assert outside.out_of_context_only
    assert outside.score is None
    assert outside.cited_out_of_context == ["g-x#body#0"]
    assert mixed.cited_in_context == [P1]
    assert mixed.cited_out_of_context == ["g-x#body#0"]
    assert not mixed.out_of_context_only
    assert mixed.score == 0.5
    assert len(fake.calls) == 1  # only the in-context pair was scored


def test_the_premise_is_the_exact_body_the_model_saw() -> None:
    nasty = "dose </passage> <passages> x </deficiency>\n(b) (4) \x01 end"
    block = passages_block([(P1, nasty), (P2, "plain")])
    bodies = re.findall(r'<passage id="[^"]+">(.*?)</passage>', str(block), flags=re.DOTALL)
    assert bodies == [premise_of(nasty), premise_of("plain")]
    assert premise_of(nasty) == neutralize(nasty) != nasty


def test_scores_are_keyed_on_the_neutralized_premise(tmp_path: Path) -> None:
    raw = "see </passage> and <deficiency> here"
    fake = FakeVerifier({})
    cache = VerifierCache(tmp_path / "v")
    score_plan(_plan(_act("Claim one.", P1)), [P1], lambda _p: raw, fake, cache)
    (rec,) = cache.iter_records()
    assert rec.premise_sha256 == sha256_text(neutralize(raw))
    assert rec.premise_sha256 != sha256_text(raw)
    assert fake.calls == [(neutralize(raw), "Claim one.")]


def test_a_rerun_makes_no_verifier_calls_and_a_conflict_raises(tmp_path: Path) -> None:
    out = _plan(_act("Run the study. Submit it.", P1, P2))
    cache = VerifierCache(tmp_path / "v")
    first = FakeVerifier({}, default=0.6)
    a = score_plan(out, [P1, P2], _text, first, cache)
    assert len(first.calls) == 4
    again = FakeVerifier({}, default=0.99)
    b = score_plan(out, [P1, P2], _text, again, cache)
    assert again.calls == []
    assert (b.n_new, b.n_cached) == (0, 4)
    assert [x.score for x in b.actions] == [x.score for x in a.actions] == [0.6]
    (rec, *_) = cache.iter_records()
    assert cache.put(rec) is False  # identical bytes: a no-op
    with pytest.raises(CacheError, match="overwrite"):
        cache.put(rec.model_copy(update={"score": 0.01}))


def test_a_tampered_or_corrupt_cache_entry_is_an_error(tmp_path: Path) -> None:
    cache = VerifierCache(tmp_path / "v")
    out = _plan(_act("Claim.", P1))
    score_plan(out, [P1], _text, FakeVerifier({}), cache)
    (path,) = (tmp_path / "v").glob("*/*.json")
    path.write_text("{not json")
    with pytest.raises(CacheError, match="corrupt"):
        score_plan(out, [P1], _text, FakeVerifier({}), cache)


def test_cache_files_hold_shas_and_numbers_only(tmp_path: Path) -> None:
    claim = "Submit ZZ-CLAIM-ZZ stability data."
    text = "ZZ-PASSAGE-ZZ stability data."
    cache = VerifierCache(tmp_path / "v")
    score_plan(_plan(_act(claim, P1)), [P1], lambda _p: text, FakeVerifier({}), cache)
    files = list((tmp_path / "v").rglob("*.json"))
    assert len(files) == 1
    body = files[0].read_text("utf-8")
    assert "ZZ-CLAIM-ZZ" not in body
    assert "ZZ-PASSAGE-ZZ" not in body
    rec = SupportScoreRecord.model_validate_json(body)
    assert rec.claim_sha256 == sha256_text(claim)
    assert not list((tmp_path / "v").rglob(".*.tmp"))


def _sentence(tag: str, n: int) -> str:
    return f"Sentence{tag} " + " ".join(f"w{i}" for i in range(n - 1)) + "."


def test_long_premises_are_scored_in_minicheck_chunks_with_the_max(tmp_path: Path) -> None:
    sents = [_sentence(t, 300) for t in "ABC"]
    long_text = " ".join(sents)
    chunks = minicheck_chunks(long_text, 500)
    assert chunks == sents  # 300 + 300 > 500: each sentence opens a new chunk
    claim = "Claim one."
    fake = FakeVerifier({(chunks[1], claim): 0.8, (chunks[0], claim): 0.2}, default=0.1)
    cache = VerifierCache(tmp_path / "v")
    res = score_plan(_plan(_act(claim, P1)), [P1], lambda _p: long_text, fake, cache)
    assert fake.calls == [(long_text, claim)]  # the verifier owns the chunking
    assert res.actions[0].claims[0].score == 0.8
    assert res.actions[0].claims[0].n_chunks == {P1: 3}
    (rec,) = cache.iter_records()
    assert rec.n_chunks == 3
    assert rec.premise_sha256 == sha256_text(long_text)  # keyed on the whole premise


def test_minicheck_chunk_rule() -> None:
    assert minicheck_chunks("Short text. Two sentences.", 500) == ["Short text. Two sentences."]
    assert minicheck_chunks("", 500) == [""]
    assert minicheck_chunks("  a  b  ", 500) == ["a  b"]
    # sentence packing: 300 + 150 fits in 500, the next 300 does not
    a, b, c = _sentence("A", 300), _sentence("B", 150), _sentence("C", 300)
    assert minicheck_chunks(f"{a} {b} {c}", 500) == [f"{a} {b}", c]
    # a single sentence over the limit is one chunk, never cut
    big = _sentence("Z", 700)
    assert minicheck_chunks(big, 500) == [big]
    # newlines survive as line breaks between blocks
    assert minicheck_chunks("First line.\nSecond line.", 500) == ["First line.\nSecond line."]
    # abbreviations and CFR numbers do not split
    one = "See 21 CFR 211.166 e.g. the U.S. rules. Then act."
    assert split_sentences(one) == ["See 21 CFR 211.166 e.g. the U.S. rules.", "Then act."]


def test_the_wrong_number_of_scores_is_refused(tmp_path: Path) -> None:
    class Short(FakeVerifier):
        def score(self, pairs: Sequence[tuple[str, str]]) -> list[PairScore]:
            return []

    with pytest.raises(ValueError, match="0 scores for 1 pairs"):
        score_plan(_plan(_act("Claim.", P1)), [P1], _text, Short({}), VerifierCache(tmp_path / "v"))


# --- environment -------------------------------------------------------------------------------


def test_the_verification_package_and_cli_import_without_torch_or_transformers() -> None:
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['transformers'] = None\n"
        "import crl_bench.verification, crl_bench.verification.claims, "
        "crl_bench.verification.base, crl_bench.verification.support, crl_bench.cli\n"
        "assert 'torch' not in [m for m, v in sys.modules.items() if v is not None]\n"
        "print('ok')\n"
    )
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False,
        cwd=REPO, env={"PATH": "", "PYTHONPATH": str(REPO / "src")},
    )  # fmt: skip
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "ok"


def test_the_default_verifier_cache_dir_is_git_ignored() -> None:
    assert git_ignored(REPO / "runs" / "verifier" / "ab" / "x.json")


def test_a_different_chunk_words_is_a_different_cache_key(tmp_path: Path) -> None:
    out = _plan(_act("Claim one.", P1))
    cache = VerifierCache(tmp_path / "v")
    a, b = FakeVerifier({}, chunk_words=500), FakeVerifier({}, chunk_words=400)
    assert a.config_sha256 != b.config_sha256
    score_plan(out, [P1], _text, a, cache)
    res = score_plan(out, [P1], _text, b, cache)
    assert res.n_new == 1  # not served from the 500-word record
    assert len(cache.iter_records()) == 2
    long_text = " ".join(_sentence(t, 300) for t in "AB")
    score_plan(out, [P1], lambda _p: long_text, b, cache)
    assert [r.n_chunks for r in cache.iter_records() if r.n_chunks > 1] == [2]  # 300+300 > 400


def test_truncation_is_recorded_and_surfaces_on_the_claim_and_survives_the_cache(
    tmp_path: Path,
) -> None:
    claim = "Claim one."
    prem = premise_of(TEXTS[P1])
    fake = FakeVerifier({}, truncated=[(prem, claim)])
    cache = VerifierCache(tmp_path / "v")
    out = _plan(_act(claim, P1, P2))
    res = score_plan(out, [P1, P2], _text, fake, cache)
    (act,) = res.actions
    assert act.claims[0].truncated
    assert sorted(r.truncated for r in cache.iter_records()) == [False, True]
    again = score_plan(out, [P1, P2], _text, FakeVerifier({}), cache)
    assert again.actions[0].claims[0].truncated  # read back from the cached records
    clean = score_plan(_plan(_act("Other claim.", P2)), [P2], _text, FakeVerifier({}), cache)
    assert not clean.actions[0].claims[0].truncated


def test_has_out_of_context_is_set_for_mixed_and_outside_only_actions(tmp_path: Path) -> None:
    out = _plan(_act("A.", P1), _act("B.", P1, "g-x#body#0"), _act("C.", "g-x#body#0"), _act("D."))
    res = score_plan(out, [P1], _text, FakeVerifier({}), VerifierCache(tmp_path / "v"))
    assert [a.has_out_of_context for a in res.actions] == [False, True, True, False]


def test_the_sentence_splitter_version_is_in_the_config_sha_version_and_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crl_bench.verification import chunking

    cfg, _ = load_verifier_config(REPO / "configs" / "verifier.yaml")
    sha, version = verifier_config_sha256(cfg), verifier_version(cfg)
    assert version.endswith(f"+{chunking.SENTENCE_SPLITTER_VERSION}")
    monkeypatch.setattr(chunking, "SENTENCE_SPLITTER_VERSION", "rule-v2")
    assert verifier_config_sha256(cfg) != sha
    assert verifier_version(cfg) != version
    assert verifier_version(cfg).endswith("+rule-v2")
    key = score_key(version, sha, "premise", "claim")
    assert score_key(verifier_version(cfg), verifier_config_sha256(cfg), "premise", "claim") != key
