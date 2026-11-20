from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import pytest
import yaml

from crl_bench.corpus.config import RetrievalConfigError, load_retrieval_config
from crl_bench.hashing import sha256_file

REAL = Path(__file__).resolve().parents[2] / "configs" / "retrieval.yaml"
SHA = "b" * 64
REV = "c" * 40


def _write(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_real_config_values() -> None:
    cfg, sha = load_retrieval_config(REAL)
    assert sha == sha256_file(REAL)
    assert cfg.corpus.profile == "full"  # ruling R1
    assert cfg.corpus.guidance_total == 150
    assert cfg.corpus.distractor_seed == 20261011
    assert (cfg.chunking.max_approx_tokens, cfg.chunking.min_approx_tokens) == (400, 40)
    assert cfg.pit.cfr_clamp is True  # ruling R3
    assert (cfg.bm25.k1, cfg.bm25.b, cfg.bm25.stemmer, cfg.bm25.stopwords) == (
        1.5,
        0.75,
        "english",
        "en",
    )
    assert (cfg.dense.max_seq_length, cfg.dense.batch, cfg.dense.dtype) == (1024, 16, "float32")
    assert (cfg.hybrid.depth, cfg.hybrid.rrf_k) == (100, 60)
    assert (cfg.rerank.enabled, cfg.rerank.depth) == (False, 50)
    assert (cfg.context.k, cfg.context.max_gold) == (8, 3)
    assert (cfg.m1.k, cfg.m1.threshold, cfg.m1.query_seed) == (8, 8, 20261011)


def test_model_defaults_equal_file() -> None:
    cfg, _ = load_retrieval_config(REAL)
    assert cfg.model_dump() == type(cfg)().model_dump()


@pytest.mark.parametrize(
    ("data", "key"),
    [
        ({"corpus": {"profile": "full", "bogus": 1}}, "corpus.bogus"),
        ({"bogus": {}}, "bogus"),
        ({"corpus": {"profile": "huge"}}, "corpus.profile"),
        ({"dense": {"revision": REV, "weights_sha256": None}}, "dense"),
        ({"dense": {"revision": "main", "weights_sha256": SHA}}, "dense.revision"),
        ({"rerank": {"revision": REV}}, "rerank"),
        ({"rerank": {"enabled": True}}, "rerank"),
        ({"chunking": {"min_approx_tokens": 400, "max_approx_tokens": 400}}, "chunking"),
        ({"context": {"k": 2, "max_gold": 3}}, "context"),
        ({"bm25": {"b": 2}}, "bm25.b"),
    ],
)
def test_invalid_configs_rejected(tmp_path: Path, data: dict[str, Any], key: str) -> None:
    with pytest.raises(RetrievalConfigError, match=key.replace(".", r"\.")):
        load_retrieval_config(_write(tmp_path, data))


def test_revision_with_weights_sha_accepted(tmp_path: Path) -> None:
    cfg, _ = load_retrieval_config(
        _write(tmp_path, {"dense": {"revision": REV, "weights_sha256": SHA}})
    )
    assert cfg.dense.revision == REV


def test_error_does_not_echo_input_anywhere(tmp_path: Path) -> None:
    secret = "sk-" + "secret-value"  # keep the literal out of this frame's source line
    path = _write(tmp_path, {"corpus": {"profile": secret}})
    with pytest.raises(RetrievalConfigError) as err:
        load_retrieval_config(path)
    assert err.value.__cause__ is None
    assert err.value.__suppress_context__
    rendered = "".join(traceback.format_exception(err.value))
    assert secret not in rendered


def test_duplicate_keys_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text("hybrid:\n  depth: 100\n  depth: 5\n", encoding="utf-8")
    with pytest.raises(RetrievalConfigError, match="duplicate key"):
        load_retrieval_config(path)


def test_non_mapping_and_bad_yaml_rejected(tmp_path: Path) -> None:
    with pytest.raises(RetrievalConfigError):
        load_retrieval_config(_write(tmp_path, [1, 2]))
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(RetrievalConfigError):
        load_retrieval_config(bad)


def test_hybrid_depth_must_cover_the_shared_deep_search(tmp_path: Path) -> None:
    with pytest.raises(RetrievalConfigError, match=r"hybrid\.depth 10 .* 19"):
        load_retrieval_config(_write(tmp_path, {"hybrid": {"depth": 10}}))
    cfg, _ = load_retrieval_config(_write(tmp_path, {"hybrid": {"depth": 19}}))  # exactly enough
    assert cfg.hybrid.depth == 19
    with pytest.raises(RetrievalConfigError, match=r"hybrid\.depth"):
        load_retrieval_config(
            _write(tmp_path, {"hybrid": {"depth": 19}, "context": {"k": 9, "max_gold": 3}})
        )
