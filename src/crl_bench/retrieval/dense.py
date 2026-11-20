"""Dense retrieval: exact cosine over L2-normalized vectors (NumPy), BGE-M3 dense head.

``sentence_transformers`` / ``torch`` / ``huggingface_hub`` are imported lazily, only by
``SentenceTransformerEncoder`` and ``CrossEncoderReranker`` (the ``dense`` extra), so importing
this module and running with ``FakeEncoder`` never needs them. Model weights are downloaded at
the pinned commit, their sha256 is verified BEFORE anything is loaded, and the pickle
``pytorch_model.bin`` is read only with torch's ``weights_only`` loading (torch >= 2.6).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from datetime import date
from importlib import metadata
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from crl_bench.hashing import sha256_file
from crl_bench.io import atomic_write_text
from crl_bench.retrieval.base import ChunkStore, Encoder, Hit, RetrievalError, rank_hits
from crl_bench.schemas import DenseIndexMeta, RetrievalConfig

Vectors = npt.NDArray[np.float32]
_WORD = re.compile(r"[a-z0-9]+")
_MODEL_FILES = (
    "config.json",
    "pytorch_model.bin",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "modules.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
)
_RERANKER_FILES = (
    "config.json",
    "model.safetensors",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
_MIN_TORCH = (2, 6)


class DenseUnavailableError(RuntimeError):
    """An optional extra (``dense`` by default, ``verify`` for the support verifier) is not
    installed."""

    def __init__(self, extra: str = "dense") -> None:
        what = "dense retrieval" if extra == "dense" else "the support verifier"
        super().__init__(f"{what} needs the extra: install with uv sync --extra {extra}")


class WeightsError(RuntimeError):
    """Model weights are unpinned or do not match their pinned sha256 (never loaded)."""


class FakeEncoder:
    """Deterministic hashed bag-of-words encoder for tests and offline docs (no model)."""

    model_id = "fake-hashed-bow"
    revision = "0" * 40

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> Vectors:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in _WORD.findall(text.lower()):
                digest = hashlib.sha256(word.encode()).digest()
                out[row, int.from_bytes(digest[:4], "big") % self.dim] += 1.0 - 2.0 * (
                    digest[4] & 1
                )
            if not out[row].any():
                out[row, 0] = 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return cast(Vectors, (out / norms).astype(np.float32))


# --- embeddings on disk -------------------------------------------------------------------------


def save_embeddings(path: Path, arr: Vectors) -> str:
    """Write ``arr`` as a plain ``.npy`` (atomic) and return its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr, allow_pickle=False)
    tmp.replace(path)
    return sha256_file(path)


def load_embeddings(path: Path, expected_sha256: str) -> Vectors:
    """Load ``path`` only if its bytes match ``expected_sha256``; never unpickles."""
    if sha256_file(path) != expected_sha256:
        raise RetrievalError(f"{path.name}: sha256 does not match the pinned value; refusing")
    try:
        arr = np.load(path, allow_pickle=False)
    except ValueError as exc:
        raise RetrievalError(f"{path.name}: not a plain numeric array ({exc})") from exc
    if arr.ndim != 2 or arr.dtype != np.float32:
        raise RetrievalError(f"{path.name}: expected a 2-D float32 array")
    return cast(Vectors, arr)


def chunk_ids_sha256(store: ChunkStore) -> str:
    return hashlib.sha256("\n".join(store.chunk_ids).encode("utf-8")).hexdigest()


def index_texts_sha256(store: ChunkStore) -> str:
    """Pins the exact text that is embedded (the index view, document-context header included)."""
    return hashlib.sha256("\n".join(store.index_texts).encode("utf-8")).hexdigest()


# --- building (resumable) -----------------------------------------------------------------------


class EmbeddingRun(NamedTuple):
    vectors: Vectors
    encode_seconds: float  # summed over every session that contributed a shard


def embed_chunks(
    store: ChunkStore,
    encoder: Encoder,
    batch: int = 256,
    *,
    shard_dir: Path | None = None,
    shard_size: int = 2048,
    progress: Callable[[str], None] | None = None,
) -> EmbeddingRun:
    """Embed every indexed chunk's index text, in chunk-id order.

    ``batch`` texts go to one ``encode`` call. With ``shard_dir`` each ``shard_size`` slice is
    checkpointed as ``shard-NNNNN.npy``; a rerun skips finished shards (resume) and refuses a
    shard directory that belongs to a different model, revision, corpus or shard size.
    """
    n = len(store)
    shards = range(0, n, shard_size)
    fingerprint = hashlib.sha256(
        f"{encoder.model_id}|{encoder.revision}|{chunk_ids_sha256(store)}|"
        f"{index_texts_sha256(store)}|{shard_size}".encode()
    ).hexdigest()
    done: dict[str, float] = {}
    state_path = shard_dir / "state.json" if shard_dir else None
    if shard_dir is not None and state_path is not None:
        shard_dir.mkdir(parents=True, exist_ok=True)
        if state_path.is_file():
            state = json.loads(state_path.read_text("utf-8"))
            if state.get("fingerprint") != fingerprint:
                raise RetrievalError(f"{shard_dir}: shards belong to a different build; remove it")
            done = dict(state["seconds"])
    parts: list[Vectors] = []
    started = time.monotonic()
    fresh = 0
    for start in shards:
        stop = min(start + shard_size, n)
        name = f"shard-{start // shard_size:05d}.npy"
        shard: Vectors | None = None
        if shard_dir is not None and name in done:
            try:
                shard = np.load(shard_dir / name, allow_pickle=False)
            except (OSError, ValueError):
                shard = None
            if shard is not None and (shard.shape != (stop - start, encoder.dim)):
                shard = None
        if shard is None:
            t0 = time.monotonic()
            pieces = [
                encoder.encode(store.index_texts[i : min(i + batch, stop)])
                for i in range(start, stop, batch)
            ]
            shard = np.concatenate(pieces).astype(np.float32, copy=False)
            if shard.shape != (stop - start, encoder.dim):
                raise RetrievalError(f"encoder returned {shard.shape} for {stop - start} chunks")
            fresh += stop - start
            if shard_dir is not None and state_path is not None:
                tmp = shard_dir / (name + ".tmp")
                with tmp.open("wb") as fh:
                    np.save(fh, shard, allow_pickle=False)
                tmp.replace(shard_dir / name)
                done[name] = time.monotonic() - t0
                atomic_write_text(
                    state_path,
                    json.dumps({"fingerprint": fingerprint, "seconds": done}, sort_keys=True),
                )
            else:
                done[name] = time.monotonic() - t0
            if progress is not None:
                took = time.monotonic() - started
                rate = fresh / took if took else 0.0
                left = (n - stop) / rate if rate else 0.0
                progress(f"embedded {stop}/{n} chunks ({rate:.1f}/s, eta {left / 60:.1f} min)")
        parts.append(shard)
    vectors = np.concatenate(parts) if parts else np.zeros((0, encoder.dim), dtype=np.float32)
    return EmbeddingRun(vectors, float(sum(done.values())))


def build_embeddings(store: ChunkStore, encoder: Encoder, batch: int = 256) -> Vectors:
    return embed_chunks(store, encoder, batch).vectors


# --- retriever ----------------------------------------------------------------------------------


class DenseRetriever:
    name = "dense"

    def __init__(self, store: ChunkStore, embeddings: Vectors, encoder: Encoder) -> None:
        if embeddings.shape != (len(store), encoder.dim):
            raise RetrievalError(
                f"embeddings {embeddings.shape} do not match {len(store)} chunks "
                f"x dim {encoder.dim}"
            )
        self.store, self.embeddings, self.encoder = store, embeddings, encoder

    def search(
        self, query: str, *, on: date, k: int, restrict_to: frozenset[str] | None = None
    ) -> list[Hit]:
        cand = self.store.candidates(on, restrict_to)
        if not cand.size:
            return []
        q = self.encoder.encode([query])[0]
        scores = np.full(len(self.store), -np.inf, dtype=np.float32)
        scores[cand] = self.embeddings[cand] @ q
        return rank_hits(self.store, scores, cand, k)


# --- real models (the ``dense`` extra) ----------------------------------------------------------


def library_versions() -> dict[str, str]:
    out = {}
    for pkg in ("sentence-transformers", "transformers", "torch"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            raise DenseUnavailableError from None
    return out


def resolve_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _cached_snapshot(
    snapshot_download: Any, model: str, revision: str, patterns: Sequence[str]
) -> Path | None:
    """The pinned snapshot from the local cache when it holds every file in ``patterns``.

    Offline (HF_HUB_OFFLINE, compute nodes without internet) a download with ``allow_patterns``
    still asks the Hub for the file list and fails, even when the snapshot is cached.
    """
    try:
        root = Path(snapshot_download(model, revision=revision, local_files_only=True))
    except Exception:  # not cached; huggingface_hub raises several types for that
        return None
    return root if all((root / p).is_file() for p in patterns) else None


def fetch_verified(
    model: str,
    revision: str | None,
    weights_sha256: str | None,
    weights_file: str,
    patterns: Sequence[str],
    extra: str = "dense",
) -> Path:
    """Download ``model`` at the pinned ``revision`` and verify the weight file's sha256.

    Returns the snapshot directory. Raises ``WeightsError`` when unpinned or on a mismatch;
    nothing is loaded here.
    """
    if revision is None or weights_sha256 is None:
        raise WeightsError(f"{model}: revision and weights_sha256 must be pinned in the config")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise DenseUnavailableError(extra) from None
    root = _cached_snapshot(snapshot_download, model, revision, patterns)
    if root is None:
        root = Path(snapshot_download(model, revision=revision, allow_patterns=list(patterns)))
    weights = (root / weights_file).resolve()
    actual = sha256_file(weights)
    if actual != weights_sha256:
        raise WeightsError(f"{model}@{revision[:8]} {weights_file}: sha256 mismatch ({actual})")
    return root


def require_weights_only_torch() -> None:
    import torch

    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if (major, minor) < _MIN_TORCH:
        raise WeightsError(f"torch {torch.__version__}: pickle weights need weights_only (>=2.6)")


class SentenceTransformerEncoder:
    """BGE-M3 dense head via sentence-transformers at the pinned revision."""

    def __init__(self, cfg: RetrievalConfig, device: str = "auto") -> None:
        library_versions()  # raises DenseUnavailableError when the extra is missing
        require_weights_only_torch()
        d = cfg.dense
        root = fetch_verified(d.model, d.revision, d.weights_sha256, d.weights_file, _MODEL_FILES)
        from sentence_transformers import SentenceTransformer

        self.device = resolve_device(device)
        self.model_id = d.model
        self.revision = d.revision or ""
        self.batch = d.batch
        self._model: Any = SentenceTransformer(
            str(root), device=self.device, model_kwargs={"weights_only": True}
        )
        self._model.max_seq_length = d.max_seq_length
        dim = self._model.get_embedding_dimension()
        if not isinstance(dim, int):
            raise RetrievalError("the model reports no embedding dimension")
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> Vectors:
        arr = self._model.encode(
            list(texts),
            batch_size=self.batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(arr, dtype=np.float32)


class CrossEncoderReranker:
    """``bge-reranker-v2-m3`` relevance scores; lazily imported, disabled by default."""

    def __init__(self, cfg: RetrievalConfig, device: str = "auto") -> None:
        library_versions()
        r = cfg.rerank
        root = fetch_verified(
            r.model, r.revision, r.weights_sha256, "model.safetensors", _RERANKER_FILES
        )
        from sentence_transformers import CrossEncoder

        self._model: Any = CrossEncoder(str(root), device=resolve_device(device))

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._model.predict([(query, p) for p in passages])]


# --- the index command's library side ------------------------------------------------------------


def index_dir(root: Path, version: str, model: str, revision: str) -> Path:
    """``data/indexes/v1/dense-bge-m3-5617a9f6`` (git-ignored)."""
    return root / version / f"dense-{model.split('/')[-1].lower()}-{revision[:8]}"


def index_meta_path(manifest_dir: Path, version: str, revision: str) -> Path:
    return manifest_dir / f"index-dense-{version}-{revision[:8]}.meta.json"


def build_dense_index(
    store: ChunkStore,
    encoder: Encoder,
    cfg: RetrievalConfig,
    cfg_sha256: str,
    version: str,
    out_dir: Path,
    *,
    device: str,
    batch: int = 256,
    shard_size: int = 2048,
    progress: Callable[[str], None] | None = None,
) -> DenseIndexMeta:
    """Embed the store (resumable via ``out_dir/shards``), write ``embeddings.npy``, return meta."""
    run = embed_chunks(
        store,
        encoder,
        batch,
        shard_dir=out_dir / "shards",
        shard_size=shard_size,
        progress=progress,
    )
    sha = save_embeddings(out_dir / "embeddings.npy", run.vectors)
    versions = library_versions() if device != "fake" else {}
    d = cfg.dense
    if store.chunk_manifest_sha256 is None or d.revision is None or d.weights_sha256 is None:
        raise RetrievalError("a verified chunk store and a pinned model are required")
    return DenseIndexMeta(
        corpus_version=version,
        model=d.model,
        revision=d.revision,
        weights_sha256=d.weights_sha256,
        sentence_transformers=versions.get("sentence-transformers", "none"),
        transformers=versions.get("transformers", "none"),
        torch=versions.get("torch", "none"),
        device=device,
        dtype="float32",
        max_seq_length=d.max_seq_length,
        batch=d.batch,
        chunk_manifest_sha256=store.chunk_manifest_sha256,
        config_sha256=cfg_sha256,
        chunk_ids_sha256=chunk_ids_sha256(store),
        index_texts_sha256=index_texts_sha256(store),
        embeddings_sha256=sha,
        shape=(int(run.vectors.shape[0]), int(run.vectors.shape[1])),
        encode_seconds=round(run.encode_seconds, 1),
        chunks_per_second=round(len(store) / run.encode_seconds, 2) if run.encode_seconds else 0.0,
    )


PROBE_QUERIES = (
    "refuse to approve an NDA",
    "inadequate stability data to support the proposed shelf life",
    "facility inspection deficiencies at the manufacturing site",
    "bioequivalence study design is not adequate",
    "clinical trial does not demonstrate substantial evidence of effectiveness",
    "validation of the analytical method",
    "risk evaluation and mitigation strategy requirements",
    "pediatric study plan requirements",
    "container closure integrity testing",
    "sterility assurance for aseptic processing",
    "impurities and degradation products specification",
    "carcinogenicity study requirements",
    "good laboratory practice nonclinical studies",
    "labeling requirements for prescription drugs",
    "data integrity and electronic records",
    "statistical analysis plan and multiplicity",
    "human factors validation for the combination product",
    "drug master file reference",
    "informed consent and institutional review board",
    "postmarketing safety reporting obligations",
)


class LoadedDense(NamedTuple):
    retriever: DenseRetriever
    warnings: list[str]  # library-version differences from the build (record in eval reports)


def load_dense_index(
    store: ChunkStore,
    cfg: RetrievalConfig,
    encoder: Encoder,
    meta_path: Path,
    emb_path: Path,
) -> LoadedDense:
    """The only way to build a ``DenseRetriever`` from embeddings on disk.

    Refuses (``RetrievalError``) unless the meta, the config, the store and the array agree:
    chunk manifest sha, chunk ids sha, index texts sha, model and revision (config and encoder),
    weights sha, max_seq_length, dtype and shape. The embeddings file must match the meta's
    sha256. A library-version difference only warns.
    """
    try:
        meta = DenseIndexMeta.model_validate_json(meta_path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise RetrievalError(f"{meta_path.name}: dense index meta unreadable ({exc})") from exc
    d = cfg.dense
    expected: dict[str, tuple[object, object]] = {
        "chunk_manifest_sha256": (meta.chunk_manifest_sha256, store.chunk_manifest_sha256),
        "chunk_ids_sha256": (meta.chunk_ids_sha256, chunk_ids_sha256(store)),
        "index_texts_sha256": (meta.index_texts_sha256, index_texts_sha256(store)),
        "model": (meta.model, d.model),
        "revision": (meta.revision, d.revision),
        "encoder model": (meta.model, encoder.model_id),
        "encoder revision": (meta.revision, encoder.revision),
        "weights_sha256": (meta.weights_sha256, d.weights_sha256),
        "max_seq_length": (meta.max_seq_length, d.max_seq_length),
        "dtype": (meta.dtype, d.dtype),
        "shape": (tuple(meta.shape), (len(store), encoder.dim)),
    }
    bad = [f"{k}: index {a!r} != current {b!r}" for k, (a, b) in expected.items() if a != b]
    if bad:
        raise RetrievalError(f"{meta_path.name}: dense index does not match: " + "; ".join(bad))
    vectors = load_embeddings(emb_path, meta.embeddings_sha256)
    if vectors.shape != tuple(meta.shape):
        raise RetrievalError(f"{emb_path.name}: array shape {vectors.shape} != meta {meta.shape}")
    warnings = []
    try:
        now = library_versions()
    except DenseUnavailableError:
        now = {}
    built = {
        "sentence-transformers": meta.sentence_transformers,
        "transformers": meta.transformers,
        "torch": meta.torch,
    }
    for pkg, version in built.items():
        if pkg in now and version != "none" and now[pkg] != version:
            warnings.append(f"{pkg} {now[pkg]} differs from the build's {version}")
    return LoadedDense(DenseRetriever(store, vectors, encoder), warnings)


class SampleCheck(NamedTuple):
    sampled: int
    min_cosine: float
    probe_queries: int
    mean_top8_overlap: float
    min_top8_overlap: int


def check_sample(
    store: ChunkStore,
    encoder: Encoder,
    embeddings: Vectors,
    n: int,
    seed: int,
    probes: Sequence[str],
) -> SampleCheck:
    """Re-encode ``n`` seeded chunks against stored vectors, and compare top-8 on probe queries.

    Does not rebuild anything. Top-8 is over all chunks (no date), exact cosine, by chunk id.
    """
    rng = np.random.default_rng(seed)
    sampled = rng.choice(len(store), size=min(n, len(store)), replace=False)
    qvecs = [encoder.encode([q])[0] for q in probes]
    stored_top = [np.argsort(-(embeddings @ qv), kind="stable")[:8] for qv in qvecs]
    # the probes' own top-8 rows are always re-encoded, so the overlap test can actually move
    pick = np.unique(np.concatenate([sampled, *stored_top])) if stored_top else np.sort(sampled)
    fresh = encoder.encode([store.index_texts[int(i)] for i in pick])
    cosine = np.einsum("ij,ij->i", fresh, embeddings[pick])
    mixed = embeddings.copy()
    mixed[pick] = fresh
    overlaps = [
        len(set(top.tolist()) & set(np.argsort(-(mixed @ qv), kind="stable")[:8].tolist()))
        for qv, top in zip(qvecs, stored_top, strict=True)
    ]
    return SampleCheck(
        sampled=int(pick.size),
        min_cosine=float(cosine.min()) if cosine.size else 1.0,
        probe_queries=len(probes),
        mean_top8_overlap=float(np.mean(overlaps)) if overlaps else 8.0,
        min_top8_overlap=int(min(overlaps)) if overlaps else 8,
    )
