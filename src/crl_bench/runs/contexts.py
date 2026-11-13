"""Frozen condition contexts for a run matrix: build, write once, discover.

One bundles file per (corpus, condition, split, inputs[, model]) with a ``.meta.json`` sidecar
that records everything the bundles depend on (corpus, index, view version, config). Rules:

- C1, locations. Only dev RETRIEVAL ``#d`` bundles are committed, under
  ``data/manifests/contexts/``. Every other file (all ``#g`` bundles, every test bundle) goes under
  the git-ignored ``data/contexts/``, and ``contexts_path`` asserts through ``git check-ignore``
  that it is ignored before anything is written there.
- C13: ORACLE is built on ``#g`` items only; RETRIEVAL on ``#g`` and ``#d``.
- C2: test letters pass through ``resolve_letters`` (frozen gold and the tag), no override.
- A file is frozen once its meta exists: identical bytes are a no-op, different bytes refuse.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import ValidationError

from crl_bench.corpus.build import corpus_paths
from crl_bench.corpus.chunk import INDEX_VIEW_VERSION
from crl_bench.corpus.config import load_retrieval_config
from crl_bench.evaluation.retrieval_eval import build_retrievers, load_letter_meta
from crl_bench.hashing import canonical_json, sha256_bytes, sha256_file, sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.pilot import discover_model_version
from crl_bench.prompts import load_prompt
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval.base import ChunkStore, Encoder, Retriever
from crl_bench.retrieval.context import (
    build_query,
    config_sha256,
    is_searchable,
    oracle_context,
    retrieval_context,
)
from crl_bench.retrieval.dense import SentenceTransformerEncoder, index_meta_path
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.matrix import (
    ResolvedLetters,
    resolve_letters,
    t1_trial0_records,
)
from crl_bench.runs.runner import (
    _REPO_ROOT,
    BatchItem,
    context_item,
    gold_item_id,
    gold_items,
    model_items,
)
from crl_bench.schemas import (
    Condition,
    ContextBundle,
    ContextsMeta,
    CorpusMeta,
    GoldDeficiency,
    GoldLetter,
    RetrievalConfig,
    RunMatrix,
    Task,
)

_SAFE: Final = re.compile(r"^[A-Za-z0-9._-]+$")
EMPTY_QUERY: Final = "the quote has no searchable text after removing furniture and redactions"
Inputs = Literal["g", "d"]


class ContextsError(ValueError):
    """Contexts cannot be built, located, or read."""


class BundleMetaMismatchError(ContextsError):
    """A bundle's corpus version or config sha disagrees with its contexts meta."""


class ContextsFrozenError(ContextsError):
    """The file is frozen and the new bytes differ."""


# --- locations (C1) -------------------------------------------------------------------------


def git_ignored(path: Path) -> bool:
    """Whether git ignores ``path`` (False outside the repo)."""
    try:
        res = subprocess.run(  # noqa: S603
            ["git", "-C", str(_REPO_ROOT), "check-ignore", "-q", str(path.resolve())],  # noqa: S607
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0


def contexts_path(
    corpus: str,
    condition: Condition,
    split: Literal["dev", "test"],
    inputs: Inputs,
    model: str | None,
    *,
    manifest_dir: Path,
    contexts_root: Path,
    is_ignored: Callable[[Path], bool] = git_ignored,
) -> tuple[Path, Path]:
    """(bundles path, meta path). Dev RETRIEVAL ``#d`` is committed next to the manifests;
    everything else must be git-ignored (``ContextsError`` otherwise)."""
    if (inputs == "d") != (model is not None):
        raise ContextsError("#d contexts are per model and #g contexts have no model")
    for part in (corpus, model or ""):
        if part and not _SAFE.match(part):
            raise ContextsError(f"unsafe name in a contexts path: {part!r}")
    if inputs == "d" and condition is Condition.ORACLE:
        raise ContextsError("oracle runs on gold inputs only (C13): no #d contexts")
    stem = f"contexts-{corpus}-{condition.value}-{split}-{inputs}" + (f"-{model}" if model else "")
    committed = split == "dev" and inputs == "d" and condition is Condition.RETRIEVAL
    root = manifest_dir / "contexts" if committed else contexts_root
    path, meta = root / f"{stem}.jsonl", root / f"{stem}.meta.json"
    if not committed:
        for p in (path, meta):
            if not is_ignored(p):
                raise ContextsError(
                    f"{p} is not git-ignored; refusing to write contexts there (C1)"
                )
    return path, meta


# --- building -------------------------------------------------------------------------------


def build_bundles(
    items: Sequence[BatchItem],
    condition: Condition,
    *,
    golds: Sequence[GoldLetter],
    retriever: Retriever,
    store: ChunkStore,
    cfg: RetrievalConfig,
    corpus_version: str,
    letter_meta: Mapping[str, object],
    skipped: dict[str, str] | None = None,
) -> list[ContextBundle]:
    """One bundle per item, with ``input_sha256`` = the hash of the run item's rendered fields.
    ``letter_meta`` maps letter id to an object with ``.on`` (the letter date). With ``skipped``,
    an item whose quote has no query (only page furniture and redaction markers) gets no bundle
    and is recorded there (item id -> reason) instead of refusing the whole file; without it,
    the context builder refuses such an item (``ContextError``)."""
    if condition is Condition.CLOSED_BOOK:
        raise ContextsError("closed-book runs have no contexts")
    gold_of: dict[str, GoldDeficiency] = {
        gold_item_id(g.letter_id, i): d for g in golds for i, d in enumerate(g.deficiencies, 1)
    }
    out: list[ContextBundle] = []
    for item in items:
        letter_id = item.item_id.rsplit("#", 1)[0]
        meta = letter_meta.get(letter_id)
        on = getattr(meta, "on", None)
        if on is None:
            raise ContextsError(f"{item.item_id}: letter {letter_id} is undated; no PIT date")
        quote = item.fields["deficiency_text"]
        if skipped is not None and not is_searchable(build_query(quote)):
            skipped[item.item_id] = EMPTY_QUERY
            continue
        if condition is Condition.ORACLE:
            gold = gold_of.get(item.item_id)
            if gold is None:
                raise ContextsError(f"{item.item_id}: oracle runs on gold inputs only (C13)")
            bundle = oracle_context(
                item.item_id, quote, on, gold, retriever, store, cfg, corpus_version=corpus_version
            )
        else:
            bundle = retrieval_context(
                item.item_id, quote, on, retriever, store, cfg, corpus_version=corpus_version
            )
        rendered = dict(context_item(bundle, quote, store).fields)
        out.append(
            bundle.model_copy(update={"input_sha256": sha256_text(canonical_json(rendered))})
        )
    return sorted(out, key=lambda b: b.item_id)


def render_bundles(bundles: Sequence[ContextBundle]) -> bytes:
    rows = sorted(bundles, key=lambda b: b.item_id)
    return "".join(b.model_dump_json() + "\n" for b in rows).encode("utf-8")


def write_bundles(
    path: Path, meta_path: Path, bundles: Sequence[ContextBundle], meta: ContextsMeta
) -> Literal["wrote", "unchanged"]:
    """Frozen write: the meta's existence freezes the file. Same bytes: no-op. Different bytes:
    refuse. The bundles go first, so a crash leaves no meta and the next run just redoes it."""
    data = render_bundles(bundles)
    if meta.bundles_sha256 != sha256_bytes(data):
        raise ContextsError("the meta's bundles_sha256 is not the sha of these bundles")
    meta_text = meta.model_dump_json(indent=2, exclude=None if meta.skipped else {"skipped"}) + "\n"
    if meta_path.exists():
        same = (
            path.is_file()
            and path.read_bytes() == data
            and meta_path.read_text("utf-8") == meta_text
        )
        if same:
            return "unchanged"
        raise ContextsFrozenError(
            f"{meta_path.name} exists and the new contexts differ (other config, corpus, index "
            f"or inputs); nothing was written; delete the meta to re-freeze deliberately"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    # No meta means an earlier write crashed (the meta goes last), so redoing the file is safe.
    atomic_write_text(path, data.decode("utf-8"))
    atomic_write_text(meta_path, meta_text)
    return "wrote"


def meta_path_for(bundles_path: Path) -> Path:
    """``contexts-x.jsonl`` -> ``contexts-x.meta.json``."""
    return bundles_path.with_name(bundles_path.name.removesuffix(".jsonl") + ".meta.json")


def read_bundles(path: Path, meta_path: Path) -> tuple[list[ContextBundle], ContextsMeta]:
    """The bundles of a frozen file, checked against the meta's sha."""
    try:
        meta = ContextsMeta.model_validate_json(meta_path.read_text("utf-8"))
        data = path.read_bytes()
        if sha256_bytes(data) != meta.bundles_sha256:
            raise ContextsError(f"{path.name} does not match its meta")
        bundles = [
            ContextBundle.model_validate_json(line) for line in data.decode("utf-8").splitlines()
        ]
    except (OSError, ValidationError) as exc:
        raise ContextsError(f"{path.name}: unreadable contexts ({type(exc).__name__})") from exc
    for b in bundles:
        if (b.corpus_version, b.retrieval_config_sha256) != (
            meta.corpus_version,
            meta.retrieval_config_sha256,
        ):
            raise BundleMetaMismatchError(
                f"{path.name}: bundle {b.item_id} disagrees with its meta (corpus or config)"
            )
    return bundles, meta


LoadedContexts = dict[tuple[str, Condition], list[tuple[ContextsMeta, list[ContextBundle]]]]


def load_contexts(m: RunMatrix, *, manifest_dir: Path, contexts_root: Path) -> LoadedContexts:
    """The frozen bundle files of the matrix, per (model alias, condition): the ``#g`` file and
    that model's ``#d`` file, each checked against its meta (a failing file raises; a missing
    one is simply absent)."""
    out: LoadedContexts = {}
    for cond in m.conditions:
        if cond is Condition.CLOSED_BOOK or m.corpus is None:
            continue
        for model in m.models:
            files: list[tuple[ContextsMeta, list[ContextBundle]]] = []
            kinds: list[tuple[Inputs, str | None]] = [("g", None), ("d", model)]
            for inputs, who in kinds:
                if inputs == "d" and cond is Condition.ORACLE:
                    continue
                path, meta = contexts_path(
                    m.corpus, cond, m.split, inputs, who,
                    manifest_dir=manifest_dir, contexts_root=contexts_root,
                    is_ignored=lambda _p: True,  # reading only: nothing is written
                )  # fmt: skip
                if meta.is_file():
                    bundles, info = read_bundles(path, meta)
                    files.append((info, bundles))
            out[(model, cond)] = files
    return out


def d_items_source(model: str, version: str, t1_sha: str) -> str:
    """What a ``#d`` contexts file was made from: this model's first-trial T1 records at this
    model version under this T1 prompt (a new T1 prompt makes the old file unusable)."""
    return f"t1-cache:{model}@{version}#t1prompt={t1_sha}"


def _usable(info: ContextsMeta, model: str, versions: Mapping[str, str], t1_sha: str) -> bool:
    return info.inputs == "g" or info.items_source == d_items_source(
        model, str(versions.get(model)), t1_sha
    )


def usable_metas(
    loaded: LoadedContexts, model: str, versions: Mapping[str, str], t1_sha: str
) -> list[ContextsMeta]:
    return [
        info
        for (who, _cond), files in sorted(loaded.items(), key=lambda kv: (kv[0][0], kv[0][1].value))
        if who == model
        for info, _ in files
        if _usable(info, model, versions, t1_sha)
    ]


def bundle_shas(
    usable: Mapping[tuple[str, Condition], Mapping[str, ContextBundle]],
) -> dict[tuple[str, Condition], dict[str, str | None]]:
    """item id -> the bundle's ``input_sha256``, per (model, condition), for ``plan_matrix``."""
    return {k: {i: b.input_sha256 for i, b in v.items()} for k, v in usable.items()}


def bundle_params(
    loaded: LoadedContexts, versions: Mapping[str, str], t1_sha: str
) -> dict[tuple[str, Condition], dict[str, tuple[tuple[str, str], ...]]]:
    """item id -> the key params a record of it must carry (corpus version, retrieval config
    sha: what ``context_item`` writes from the bundle; index view version: the contexts meta's)."""
    out: dict[tuple[str, Condition], dict[str, tuple[tuple[str, str], ...]]] = {}
    for (model, cond), files in loaded.items():
        out[(model, cond)] = {
            b.item_id: (
                ("corpus_version", b.corpus_version),
                ("index_view_version", info.index_view_version),
                ("retrieval_config_sha256", b.retrieval_config_sha256),
            )
            for info, bundles in files
            if _usable(info, model, versions, t1_sha)
            for b in bundles
        }
    return out


def bundle_skips(
    loaded: LoadedContexts, versions: Mapping[str, str], t1_sha: str
) -> dict[tuple[str, Condition], dict[str, str]]:
    """item id -> why its usable contexts file has no bundle for it, per (model, condition)."""
    out: dict[tuple[str, Condition], dict[str, str]] = {}
    for (model, cond), files in loaded.items():
        out[(model, cond)] = {
            item_id: why
            for info, _ in files
            if _usable(info, model, versions, t1_sha)
            for item_id, why in info.skipped.items()
        }
    return out


def bundle_queries(
    usable: Mapping[tuple[str, Condition], Mapping[str, ContextBundle]],
) -> dict[tuple[str, Condition], dict[str, str]]:
    """item id -> the query sha the bundle was built from, to spot a changed quote."""
    return {k: {i: b.query_sha256 for i, b in v.items()} for k, v in usable.items()}


def plan_bundle_args(
    loaded: LoadedContexts,
    versions: Mapping[str, str],
    t1_sha: str,
    chunk_store: ChunkStore | None = None,
) -> dict[str, Any]:
    """The bundle arguments of ``plan_matrix`` (hashes, params, query shas) for these contexts.
    With a chunk store the bundles themselves go along, so T4 RAG cells hash their rendered
    input (without one they match through params, which needs no corpus text)."""
    usable = usable_bundles(loaded, versions, t1_sha)
    out: dict[str, Any] = {
        "bundles": bundle_shas(usable),
        "bundle_params": bundle_params(loaded, versions, t1_sha),
        "bundle_queries": bundle_queries(usable),
        "bundle_skips": bundle_skips(loaded, versions, t1_sha),
    }
    if chunk_store is not None:
        out["chunk_store"] = chunk_store
        out["bundle_objects"] = usable
        out["bundle_views"] = usable_views(loaded, versions, t1_sha)
    return out


def usable_views(
    loaded: LoadedContexts, versions: Mapping[str, str], t1_sha: str
) -> dict[tuple[str, Condition], dict[str, str]]:
    """item id -> the index view version its contexts file recorded (C11)."""
    out: dict[tuple[str, Condition], dict[str, str]] = {}
    for (model, cond), files in loaded.items():
        out[(model, cond)] = {
            b.item_id: info.index_view_version
            for info, bundles in files
            if _usable(info, model, versions, t1_sha)
            for b in bundles
        }
    return out


def usable_bundles(
    loaded: LoadedContexts, versions: Mapping[str, str], t1_sha: str
) -> dict[tuple[str, Condition], dict[str, ContextBundle]]:
    """The bundles a run may use: ``#g`` files always; a ``#d`` file only when its
    ``items_source`` is exactly this model's T1 cache at this model version under this T1 prompt,
    else it is ignored and its items read as having no bundle."""
    out: dict[tuple[str, Condition], dict[str, ContextBundle]] = {}
    for (model, cond), files in loaded.items():
        keep: dict[str, ContextBundle] = {}
        for info, bundles in files:
            if not _usable(info, model, versions, t1_sha):
                continue
            keep.update({b.item_id: b for b in bundles})
        out[(model, cond)] = keep
    return out


# --- the command ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextsResult:
    path: Path
    meta_path: Path
    status: Literal["wrote", "unchanged"]
    n_items: int
    meta: ContextsMeta


def generate_contexts(
    m: RunMatrix,
    condition: Condition,
    *,
    models: Sequence[str] | None,
    runs_dir: Path,
    manifest_dir: Path,
    corpus_dir: Path,
    indexes_dir: Path,
    gold_dir: Path,
    interim_dir: Path,
    export: str,
    config_path: Path,
    contexts_root: Path,
    tag_exists: Callable[[str], bool],
    is_ignored: Callable[[Path], bool] = git_ignored,
    device: str = "auto",
    model_version: str | None = None,
    encoder_factory: Callable[[RetrievalConfig, str], Encoder] = SentenceTransformerEncoder,
    schemas: Mapping[str, Mapping[Task, str]] | None = None,
    cfgs: Mapping[str, ModelConfig] | None = None,
) -> list[ContextsResult]:
    """Build and freeze the contexts the matrix needs for ``condition``: ``#g`` when it has gold
    inputs, ``#d`` per model when it has model inputs (RETRIEVAL only, C13). ``schemas``
    (``output_schemas(cfgs)``, the CLI passes it) keeps a T1 record of another output schema
    from feeding ``#d`` items, and ``cfgs`` one made under other model params."""
    if condition is Condition.CLOSED_BOOK or m.corpus is None:
        raise ContextsError("contexts need a retrieval or oracle condition and a corpus version")
    if condition not in m.conditions:
        raise ContextsError(f"matrix {m.name!r} does not run the {condition.value} condition")
    want_g = "gold" in m.t23_inputs and not models
    want_d = "model" in m.t23_inputs and condition is Condition.RETRIEVAL
    if condition is Condition.ORACLE:
        if models:
            raise ContextsError("oracle runs on gold inputs only (C13): --model is not allowed")
        if "gold" not in m.t23_inputs:
            raise ContextsError("oracle runs on gold inputs only (C13): the matrix has none")
    if models and not want_d:
        raise ContextsError("--model asks for #d contexts but the matrix has no model inputs")
    if not (want_g or want_d):
        raise ContextsError("nothing to build for this matrix and condition")
    chosen = list(models) if models else list(m.models)
    unknown = sorted(set(chosen) - set(m.models))
    if unknown:
        raise ContextsError(f"models {unknown} are not in matrix {m.name!r}")

    resolved: ResolvedLetters = resolve_letters(
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )
    # Every destination is checked before any corpus or index work.
    plan: list[tuple[Inputs, str | None, Path, Path]] = []
    if want_g:
        plan.append(("g", None, *contexts_path(
            m.corpus, condition, m.split, "g", None,
            manifest_dir=manifest_dir, contexts_root=contexts_root, is_ignored=is_ignored,
        )))  # fmt: skip
    if want_d:
        for name in chosen:
            plan.append(("d", name, *contexts_path(
                m.corpus, condition, m.split, "d", name,
                manifest_dir=manifest_dir, contexts_root=contexts_root, is_ignored=is_ignored,
            )))  # fmt: skip

    cfg, cfg_file_sha = load_retrieval_config(config_path)
    store = ChunkStore.load(corpus_dir, manifest_dir, m.corpus, cfg.pit)
    built = build_retrievers(
        [m.retriever], store, cfg, version=m.corpus, manifest_dir=manifest_dir,
        indexes_dir=indexes_dir, device=device, encoder_factory=encoder_factory,
    )  # fmt: skip
    retriever = built.ready.get(m.retriever)
    if retriever is None:
        why = built.skipped.get(m.retriever, "unavailable")
        hint = "; run `uv sync --extra dense`" if "extra not installed" in why else ""
        raise ContextsError(f"retriever {m.retriever}: {why}{hint}")
    letter_meta = load_letter_meta(manifest_dir, export)
    _, _, corpus_meta_path = corpus_paths(manifest_dir, m.corpus)
    corpus_meta = CorpusMeta.model_validate_json(corpus_meta_path.read_text("utf-8"))
    index_sha = (
        sha256_file(index_meta_path(manifest_dir, m.corpus, str(cfg.dense.revision)))
        if m.retriever in ("dense", "hybrid")
        else None
    )
    from crl_bench.runs.execute import ExecuteError, load_run_texts  # execute imports this module

    cache = ResponseCache(runs_dir / "cache")
    t1 = load_prompt(m.prompts.T1)
    results: list[ContextsResult] = []
    for inputs, alias, path, meta_path in plan:
        if inputs == "g":
            items = gold_items(resolved.golds)
            source = f"dev-gold:{m.dev_gold.name}" if m.dev_gold else f"gold:{m.gold}:{m.split}"
        else:
            if alias is None:
                raise ContextsError("a #d context needs a model")
            version = model_version or discover_model_version(cache, alias, t1, resolved.letter_ids)
            try:  # letter text lets a T1 record of an older text read as stale
                texts: dict[str, str] | None = load_run_texts(
                    manifest_dir, interim_dir, export, resolved.letter_ids
                )
            except (OSError, ExecuteError):
                texts = None
            records = t1_trial0_records(
                cache, m, {alias: version}, t1.sha256, texts, schemas, cfgs
            )[alias]
            items, _, _ = model_items(resolved.letter_ids, records)
            source = d_items_source(alias, version, t1.sha256)
        if not items:
            raise ContextsError(f"no {inputs} items for {alias or 'gold'}: nothing to build")
        skipped: dict[str, str] = {}
        bundles = build_bundles(
            items, condition, golds=resolved.golds, retriever=retriever, store=store, cfg=cfg,
            corpus_version=m.corpus, letter_meta=letter_meta, skipped=skipped,
        )  # fmt: skip
        meta = ContextsMeta(
            corpus_version=m.corpus,
            corpus_meta_sha256=sha256_file(corpus_meta_path),
            chunk_manifest_sha256=store.chunk_manifest_sha256 or corpus_meta.chunks_manifest_sha256,
            docs_manifest_sha256=corpus_meta.docs_manifest_sha256,
            index_meta_sha256=index_sha,
            index_view_version=INDEX_VIEW_VERSION,
            retriever=m.retriever,
            retrieval_config_sha256=config_sha256(cfg),
            retrieval_config_file_sha256=cfg_file_sha,
            condition=condition,
            split=m.split,
            inputs=inputs,
            model=alias,
            items_source=source,
            n_items=len(bundles),
            bundles_sha256=sha256_bytes(render_bundles(bundles)),
            skipped=dict(sorted(skipped.items())),
        )
        status = write_bundles(path, meta_path, bundles, meta)
        results.append(ContextsResult(path, meta_path, status, len(bundles), meta))
    return results
