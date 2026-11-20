"""The orchestration behind ``crl-bench verify`` (kept out of ``cli.py``)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from crl_bench.corpus.config import load_retrieval_config
from crl_bench.providers.config import DEFAULT_MODELS_PATH, load_models
from crl_bench.retrieval.base import ChunkStore
from crl_bench.runs.contexts import load_contexts
from crl_bench.runs.matrix import (
    MatrixError,
    load_matrix,
    require_default_inputs,
    resolve_letters,
)
from crl_bench.runs.report import require_ignored_output
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition, VerifierConfig
from crl_bench.verification.base import (
    Verifier,
    load_verifier_config,
    verifier_config_sha256,
    verifier_version,
)
from crl_bench.verification.run import verify_matrix
from crl_bench.verification.support import VerifierCache


def pin_lines(verifier_path: Path) -> list[str]:
    """What the config pins; no download, no torch."""
    cfg, file_sha = load_verifier_config(verifier_path)
    size = f"{cfg.weights_bytes} bytes" if cfg.weights_bytes else "size not recorded"
    return [
        f"model {cfg.model}",
        f"revision {cfg.revision}",
        f"weights {cfg.weights_file} sha256 {cfg.weights_sha256} ({size})",
        f"version {verifier_version(cfg)}",
        f"scoring config sha256 {verifier_config_sha256(cfg)}; file sha256 {file_sha}",
    ]


def run_verify(
    *,
    matrix: str,
    model: str | None,
    condition: str,
    verifier_path: Path,
    matrix_path: Path,
    runs_dir: Path,
    cache_dir: Path | None,
    manifest_dir: Path,
    gold_dir: Path,
    contexts_dir: Path,
    corpus_dir: Path,
    retrieval_config: Path,
    export: str,
    tag_exists: Callable[[str], bool],
    verifier_factory: Callable[[VerifierConfig], Verifier],
    is_ignored: Callable[[Path], bool] | None = None,
    models_path: Path = DEFAULT_MODELS_PATH,
) -> list[str]:
    """Score the matrix's current T4 RAG records; the report lines are counts only."""
    if condition not in ("retrieval", "oracle"):
        raise MatrixError("--condition must be retrieval or oracle (never closed-book, C-1)")
    m, _ = load_matrix(matrix_path, matrix)
    if model is not None:
        if model not in m.models:
            raise MatrixError(f"--model {model!r} is not in matrix {m.name!r}: {m.models}")
        m = m.model_copy(update={"models": [model]})
    cache = VerifierCache(cache_dir if cache_dir is not None else runs_dir / "verifier")
    require_ignored_output(cache.root / "x.json", is_ignored)  # scores stay out of git (C-11)
    cond = Condition(condition)
    if cond not in m.conditions:
        raise MatrixError(f"matrix {m.name!r} has no {condition} condition")
    require_default_inputs(m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export)
    resolved = resolve_letters(  # the C2 gate, before any contexts, text or model
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )
    cfg, _ = load_verifier_config(verifier_path)
    rcfg, _ = load_retrieval_config(retrieval_config)
    chunk_store = ChunkStore.load(corpus_dir, manifest_dir, str(m.corpus), rcfg.pit)
    contexts = load_contexts(m, manifest_dir=manifest_dir, contexts_root=contexts_dir)
    store = RunStore(runs_dir)
    summary = verify_matrix(
        m, resolved, store, contexts, chunk_store, verifier_factory(cfg), cache,
        conditions=(cond,), cfgs=load_models(models_path),
    )  # fmt: skip
    return [f"matrix {m.name}, {condition}, verifier {verifier_version(cfg)}", *summary.lines()]
