from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from crl_bench.hashing import cache_key, canonical_json, sha256_file, sha256_text
from crl_bench.schemas import Condition, RunKey, Task

_SHA = "0" * 64


def _key(**overrides: object) -> RunKey:
    fields: dict[str, object] = {
        "task": Task.T4_REMEDIATION,
        "condition": Condition.RETRIEVAL,
        "item_id": "crl-0001-d03",
        "model": "qwen3-8b",
        "model_version": "2025-04-29",
        "prompt_sha256": _SHA,
        "input_sha256": _SHA,
        "output_schema_sha256": _SHA,
        "params": {"temperature": 0.7},
        "trial_id": 0,
    }
    fields.update(overrides)
    return RunKey.model_validate(fields)


def test_sha256_file_streams_large_files(tmp_path: Path) -> None:
    data = b"x" * (3 * (1 << 20) + 17)
    path = tmp_path / "letter.pdf"
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_canonical_json_is_order_independent() -> None:
    assert canonical_json({"b": 1, "a": [1, 2]}) == canonical_json({"a": [1, 2], "b": 1})


def test_canonical_json_rejects_nan() -> None:
    with pytest.raises(ValueError, match="JSON compliant"):
        canonical_json({"x": float("nan")})


def test_cache_key_is_stable() -> None:
    assert cache_key(_key()) == cache_key(_key())


@given(a=st.integers(min_value=0, max_value=100), b=st.integers(min_value=0, max_value=100))
def test_distinct_trials_never_share_a_cache_key(a: int, b: int) -> None:
    # The proposal's 3 samples per item must stay independent; collapsing them would
    # silently turn pass^3 into pass@1.
    assert (cache_key(_key(trial_id=a)) == cache_key(_key(trial_id=b))) == (a == b)


@pytest.mark.parametrize(
    "override",
    [
        {"condition": Condition.ORACLE},
        {"model_version": "2025-07-01"},
        {"prompt_sha256": sha256_text("v2")},
        {"params": {"temperature": 0.0}},
    ],
)
def test_cache_key_changes_with_any_input(override: dict[str, object]) -> None:
    assert cache_key(_key(**override)) != cache_key(_key())
