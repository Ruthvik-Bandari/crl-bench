"""MiniCheck-Flan-T5-Large for real (the ``verify`` extra; ~3.1 GB of weights).

Live-marked: runs only with CRL_BENCH_LIVE=1 and torch + transformers installed. It downloads the
pinned weights into the HF cache on first use and checks their sha256 before loading.
"""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any

import pytest

from crl_bench.retrieval import ChunkStore
from crl_bench.retrieval.dense import WeightsError
from crl_bench.verification.base import load_verifier_config
from crl_bench.verification.chunking import minicheck_chunks
from crl_bench.verification.support import VerifierCache
from tests.unit.test_verify_run import _setup, _t4_reply, _verify

REPO = Path(__file__).resolve().parents[2]
DOC = "A group of students gather in the school library to study for their upcoming final exams."
CLAIM_1 = "The students are preparing for an examination."
CLAIM_2 = "The students are on vacation."

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("CRL_BENCH_LIVE") != "1", reason="set CRL_BENCH_LIVE=1"),
    pytest.mark.skipif(
        importlib.util.find_spec("torch") is None
        or importlib.util.find_spec("transformers") is None,
        reason="needs the verify extra",
    ),
]


@pytest.fixture(scope="module")
def verifier() -> Any:
    from crl_bench.verification.minicheck import MiniCheckT5

    cfg, _ = load_verifier_config(REPO / "configs" / "verifier.yaml")
    return MiniCheckT5(cfg)


def test_the_readme_pair_matches_the_reference_probabilities(verifier: Any) -> None:
    a, b = verifier.score([(DOC, CLAIM_1), (DOC, CLAIM_2)])
    print(
        f"README parity: {a.score!r} (ref 0.9805923700332642), "
        f"{b.score!r} (ref 0.007121307775378227)"
    )
    assert a.score == pytest.approx(0.9805923700332642, abs=1e-3)
    assert b.score == pytest.approx(0.007121307775378227, abs=1e-3)
    assert not a.truncated
    assert a.n_chunks == 1


def test_a_premise_over_500_words_is_the_max_over_its_minicheck_chunks(verifier: Any) -> None:
    filler = " ".join(f"word{i}" for i in range(299))
    sentences = [
        f"{DOC}",
        f"Filler one {filler}.",
        f"Filler two {filler}.",
        f"Filler three {filler}.",
    ]
    long_premise = " ".join(sentences)
    assert len(long_premise.split()) > 500
    chunks = minicheck_chunks(long_premise, 500)
    assert len(chunks) >= 3
    (whole,) = verifier.score([(long_premise, CLAIM_1)])
    parts = verifier.score([(c, CLAIM_1) for c in chunks])
    print(f"long premise: {len(chunks)} chunks, whole {whole.score!r}, "
          f"per chunk {[round(p.score, 6) for p in parts]}")  # fmt: skip
    assert whole.n_chunks == len(chunks)
    assert whole.score == pytest.approx(max(p.score for p in parts), abs=1e-3)
    assert whole.score > 0.9  # the supporting sentence sits in the first chunk


def test_a_pair_over_the_input_limit_is_reported_truncated(verifier: Any) -> None:
    one_huge_sentence = "Start " + " ".join(f"tok{i}" for i in range(3000)) + "."
    (res,) = verifier.score([(one_huge_sentence, CLAIM_1)])
    assert res.truncated
    assert res.n_chunks == 1


def test_a_changed_weights_sha_raises_before_loading() -> None:
    from crl_bench.verification.minicheck import MiniCheckT5

    cfg, _ = load_verifier_config(REPO / "configs" / "verifier.yaml")
    bad = cfg.model_copy(update={"weights_sha256": "0" * 64})
    with pytest.raises(WeightsError, match="sha256 mismatch"):
        MiniCheckT5(bad)


def test_verify_run_on_a_two_record_synthetic_cache_is_byte_stable(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any], verifier: Any
) -> None:
    cs, bundle = store_and_bundle
    m, store, resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(bundle.passage_ids[0]))
    cache = VerifierCache(tmp_path / "ver")
    first = _verify(m, resolved, store, ctx, cs, verifier, cache)
    files = {p: p.read_bytes() for p in sorted((tmp_path / "ver").rglob("*.json"))}
    assert files
    second = _verify(m, resolved, store, ctx, cs, verifier, cache)
    assert second.new == 0
    assert second.pairs == first.pairs
    assert {p: p.read_bytes() for p in sorted((tmp_path / "ver").rglob("*.json"))} == files


def test_throughput_on_200_pairs(verifier: Any) -> None:
    pairs = [
        (f"{DOC} Passage number {i} adds a few more words about libraries and exams.", CLAIM_1)
        for i in range(200)
    ]
    t = time.monotonic()
    out = verifier.score(pairs)
    secs = time.monotonic() - t
    print(f"throughput: 200 pairs in {secs:.2f} s = {200 / secs:.1f} pairs/s on {verifier.device}")
    assert len(out) == 200


def test_manual_truncation_equals_the_tokenizers_own(verifier: Any) -> None:
    tok = verifier._tokenizer
    text = "predict: " + " ".join(f"tok{i}" for i in range(3000)) + tok.eos_token + "claim"
    own = tok(text, max_length=2048, truncation=True)["input_ids"]
    full = tok(text, truncation=False)["input_ids"]
    assert len(full) > 2048
    assert [*full[:2047], full[-1]] == own
