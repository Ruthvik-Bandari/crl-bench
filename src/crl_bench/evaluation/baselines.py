"""Baselines for T3 (keyword and embedding retrieval) and T2 (majority class).

A T3 baseline reads the deficiency quote, searches the corpus on the letter date (the point-in-time
rule is the retriever's), and offers the targets of its first ``docs_k`` distinct documents, one
citation per document in rank order. It is scored by the same Hit@k rows as a model
(``t3_hit_lines`` from the scorer), so the tables are comparable line by line. It uses no
condition passages and no model. Every corpus document has exactly one target, so a document
is a citation.

The T2 baseline predicts the most common primary category of the dev gold (readable items only,
ties to the first category in value order) for every readable item.

The report holds aggregates only and has no timestamps: the same inputs give the same bytes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

from crl_bench.annotation.freeze import GoldError, frozen_meta, labels_line, load_gold
from crl_bench.annotation.silver import AI_DISCLOSURE, LABELS_LINE_AI
from crl_bench.annotation.tasks import committed_text_hashes
from crl_bench.corpus.config import load_retrieval_config
from crl_bench.evaluation.agreement import N_RESAMPLES, cluster_bootstrap, fmt_ci, fmt_metric
from crl_bench.evaluation.retrieval_eval import (
    DEFAULT_EXPORT,
    LetterMeta,
    RetrievalEvalError,
    build_retrievers,
    load_dev_gold,
    load_letter_meta,
)
from crl_bench.evaluation.score import (
    DEV_BANNER,
    GoldItem,
    ScoreError,
    T3Sample,
    check_anchor,
    gold_item_index,
    gold_targets,
    t3_hit_lines,
)
from crl_bench.retrieval.base import ChunkStore, Encoder, Retriever
from crl_bench.retrieval.context import build_query, config_sha256
from crl_bench.retrieval.dense import SentenceTransformerEncoder
from crl_bench.schemas import Category, GoldLetter, RetrievalConfig

DOCS_K: Final = 3
DEPTH: Final = 20  # chunks searched to find DOCS_K distinct documents


def baseline_t3_samples(
    items: Sequence[GoldItem],
    retriever: Retriever,
    store: ChunkStore,
    letter_meta: Mapping[str, LetterMeta],
    *,
    docs_k: int = DOCS_K,
    depth: int = DEPTH,
) -> list[T3Sample]:
    """One T3 sample per gold item: the targets of the first ``docs_k`` distinct documents the
    retriever returns on the letter date, one citation per document, in rank order."""
    out: list[T3Sample] = []
    for item in items:
        info = letter_meta.get(item.letter_id)
        if info is None:
            raise RetrievalEvalError(f"{item.letter_id}: no letter date in the manifest")
        hits = retriever.search(build_query(item.deficiency.quote), on=info.on, k=depth)
        offers: list[tuple[str, ...]] = []
        seen: set[int] = set()
        for h in hits:
            doc_idx = int(store.doc_of_chunk[store.position[h.chunk_id]])
            if doc_idx in seen:
                continue
            seen.add(doc_idx)
            offers.append(tuple(store.docs[doc_idx].target_ids))
            if len(offers) == docs_k:
                break
        out.append(
            T3Sample(
                item.item_id,
                item.letter_id,
                item.family,
                0,
                gold_targets(item.deficiency),
                gold_targets(item.deficiency, chosen_only=True),
                tuple(offers),
                (),
                len(offers),
                0,
                0,
            )
        )
    return out


def majority_t2(golds_dev: Sequence[GoldLetter]) -> Category | None:
    """The most common primary category over the readable deficiencies; None without any."""
    counts = Counter(
        d.primary_category for g in golds_dev for d in g.deficiencies if not d.unreadable
    )
    if not counts:
        return None
    best = max(counts.values())
    return min((c for c, n in counts.items() if n == best), key=lambda c: c.value)


def majority_accuracy(
    items: Sequence[GoldItem], category: Category, n_resamples: int = N_RESAMPLES
) -> tuple[float | None, str, int]:
    """Accuracy of predicting ``category`` for every readable item, its CI text and the count."""
    readable = [i for i in items if not i.deficiency.unreadable]

    def acc(sample: list[GoldItem]) -> float | None:
        return (
            None
            if not sample
            else sum(i.deficiency.primary_category is category for i in sample) / len(sample)
        )

    clusters: dict[str, list[GoldItem]] = {}
    for i in readable:
        clusters.setdefault(i.family, []).append(i)
    ci = cluster_bootstrap(clusters, acc, n_resamples=n_resamples)
    return acc(readable), fmt_ci(ci), len(readable)


def render_baselines(
    *,
    title: str,
    split: str,
    gold_label: str,
    corpus: str,
    cfg_sha: str,
    index_lines: Sequence[str],
    samples: Mapping[str, list[T3Sample]],
    skipped: Mapping[str, str],
    majority: tuple[Category | None, tuple[float | None, str, int] | None, str],
    n_resamples: int,
    labels: str = "",
) -> str:
    out: list[str] = []
    if split == "dev":
        out += [f"> **{DEV_BANNER}**", ""]
    out += [
        f"# {title}",
        "",
        "Aggregates only: no letter text, no quotes, no per-item labels. CIs are percentile "
        "cluster-bootstrap 95% intervals that resample families.",
        "",
        "## Setup",
        "",
        f"- gold: {gold_label}, split `{split}`; corpus {corpus}; "
        f"retrieval config sha256 {cfg_sha}",
        *([f"- {labels}"] if labels else []),
        *([f"- {AI_DISCLOSURE}"] if LABELS_LINE_AI in labels else []),
        f"- each T3 baseline offers at most {DOCS_K} distinct documents (their targets, one "
        "citation per document, in rank order), searched on the letter date; it uses no "
        "condition passages and no model",
        "- rows are the scorer's Hit@k rows (`t3_hit_lines`), so they line up with a model's",
    ]
    out += [f"- {line}" for line in index_lines]
    out.append("")
    for name in ("bm25", "dense", "hybrid"):
        if name in skipped:
            out += [f"## T3 baseline: {name}", "", f"NOT RUN: {skipped[name]}", ""]
        elif name in samples:
            s = samples[name]
            out += [f"## T3 baseline: {name}", "", f"{len(s)} samples.", ""]
            out += t3_hit_lines(s, n_resamples)
            out.append("")
    cat, acc, note = majority
    out += ["## T2 baseline: majority class", ""]
    if cat is None or acc is None:
        out += [f"NOT EVALUATED ({note})", ""]
    else:
        value, ci, n = acc
        out += [
            f"- class `{cat.value}` ({note}), predicted for every readable item",
            f"- accuracy: {fmt_metric(value)}; 95% CI {ci} (readable items {n})",
            "",
        ]
    return "\n".join(out) + "\n"


def run_baselines(
    *,
    gold_version: str | None,
    dev_gold: Path | None,
    split: str,
    corpus: str,
    retrievers: Sequence[str],
    gold_dir: Path,
    manifest_dir: Path,
    corpus_dir: Path,
    indexes_dir: Path,
    retrieval_config: Path,
    export: str = DEFAULT_EXPORT,
    device: str = "auto",
    tag_exists: Callable[[str], bool],
    encoder_factory: Callable[[RetrievalConfig, str], Encoder] = SentenceTransformerEncoder,
    n_resamples: int = N_RESAMPLES,
) -> str:
    """Load gold (frozen, or an unfrozen dev file for the dev split), run the requested
    retrievers and render the baseline report. The test split needs the frozen gold and its tag
    (C2), as a model score does."""
    if dev_gold is not None and split != "dev":
        raise ScoreError("--dev-gold is for --split dev only; a test baseline needs frozen gold")
    if (gold_version is None) == (dev_gold is None):
        raise ScoreError("give exactly one of a frozen gold version and --dev-gold")
    if dev_gold is not None:
        golds = load_dev_gold(
            gold_version=None, dev_gold_path=dev_gold, manifest_dir=manifest_dir, export=export,
            purpose="baseline",
        )  # fmt: skip
        label = f"dev file {dev_gold.name}"
    else:
        version = str(gold_version)
        golds = load_gold(version, split, gold_dir=gold_dir, manifest_dir=manifest_dir)
        if split == "test" and not tag_exists(f"gold-{version}"):
            raise ScoreError(f"git tag gold-{version} does not exist; the test gold is not frozen")
        label = version
    if not golds:
        raise ScoreError("the gold source has no letters")
    check_anchor(golds, committed_text_hashes(manifest_dir, export))
    meta = load_letter_meta(manifest_dir, export)
    family_of = {}
    for g in golds:
        if g.letter_id not in meta:
            raise RetrievalEvalError(f"{g.letter_id}: no letter date and family in the manifest")
        family_of[g.letter_id] = meta[g.letter_id].family_id
    items = gold_item_index(golds, family_of)
    cfg, _ = load_retrieval_config(retrieval_config)
    store = ChunkStore.load(corpus_dir, manifest_dir, corpus, cfg.pit)
    built = build_retrievers(
        list(retrievers), store, cfg, version=corpus, manifest_dir=manifest_dir,
        indexes_dir=indexes_dir, device=device, encoder_factory=encoder_factory,
    )  # fmt: skip
    samples = {
        name: baseline_t3_samples(items, r, store, meta) for name, r in sorted(built.ready.items())
    }
    # The majority class comes from DEV gold: the scored dev gold itself (in-sample, stated), or
    # the frozen dev gold of the same version when scoring the test split.
    if split == "dev":
        majority_golds: list[GoldLetter] | None = list(golds)
        note = "majority of this dev gold; in-sample"
    else:
        try:
            majority_golds = load_gold(
                str(gold_version), "dev", gold_dir=gold_dir, manifest_dir=manifest_dir
            )
            note = f"majority of the frozen dev gold {gold_version}"
        except (GoldError, OSError, KeyError):
            majority_golds = None
            note = "no frozen dev gold"
    cat = None if majority_golds is None else majority_t2(majority_golds)
    acc = None if cat is None else majority_accuracy(items, cat, n_resamples)
    return render_baselines(
        title=f"Baselines: {corpus} on gold {label} ({split})",
        split=split, gold_label=label, corpus=corpus, cfg_sha=config_sha256(cfg),
        index_lines=built.index_lines, samples=samples, skipped=built.skipped,
        majority=(cat, acc, note), n_resamples=n_resamples,
        labels=labels_line(
            golds, None if dev_gold is not None else frozen_meta(str(gold_version), gold_dir)
        ),
    )  # fmt: skip
