from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from crl_bench.corpus.config import RetrievalConfigError, load_retrieval_config
from crl_bench.hashing import sha256_file

REAL = Path("configs/retrieval.yaml")
SHA = "b" * 64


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
    "data",
    [
        {"corpus": {"profile": "full", "bogus": 1}},
        {"bogus": {}},
        {"corpus": {"profile": "huge"}},
        {"dense": {"revision": "abc123"}},
        {"rerank": {"revision": "abc123"}},
        {"rerank": {"enabled": True}},
        {"chunking": {"min_approx_tokens": 400, "max_approx_tokens": 400}},
        {"context": {"k": 2, "max_gold": 3}},
        {"bm25": {"b": 2}},
    ],
)
def test_invalid_configs_rejected(tmp_path: Path, data: dict[str, Any]) -> None:
    with pytest.raises(RetrievalConfigError):
        load_retrieval_config(_write(tmp_path, data))


def test_revision_with_weights_sha_accepted(tmp_path: Path) -> None:
    cfg, _ = load_retrieval_config(
        _write(tmp_path, {"dense": {"revision": "abc123", "weights_sha256": SHA}})
    )
    assert cfg.dense.revision == "abc123"


def test_error_does_not_echo_input(tmp_path: Path) -> None:
    with pytest.raises(RetrievalConfigError) as err:
        load_retrieval_config(_write(tmp_path, {"corpus": {"profile": "sk-secret-value"}}))
    assert "sk-secret-value" not in str(err.value)


def test_non_mapping_and_bad_yaml_rejected(tmp_path: Path) -> None:
    with pytest.raises(RetrievalConfigError):
        load_retrieval_config(_write(tmp_path, [1, 2]))
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(RetrievalConfigError):
        load_retrieval_config(bad)
