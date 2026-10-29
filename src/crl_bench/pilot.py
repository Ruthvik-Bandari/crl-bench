"""Week-1 pilot: select letters, run T1 then closed-book T2+T3 on each deficiency, and write a
text-free, deterministic report (aggregates and letter ids only).

Everything here is deterministic given the seed and the cache: selection uses a seeded RNG, the
report has no timestamps, and every table is sorted. A re-run with a warm cache makes no calls
and rewrites a byte-identical report.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

from pydantic import BaseModel

from crl_bench.evaluation.quotes import match_quote
from crl_bench.hashing import cache_key, canonical_json, sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.pilot_refs import RefInput, RefRow, analyze_references
from crl_bench.pilot_scored import (
    MAX_REASON_CHARS,
    ErrorRow,
    LedgerRow,
    LetterRow,
    MetaRow,
    QuoteRow,
    RecordRow,
    RefRowModel,
    ScoredFixture,
    finalize,
    render_scored,
    short,
)
from crl_bench.pilot_scored import paragraph_not_checked as paragraph_not_checked
from crl_bench.pilot_scored import percentile as percentile
from crl_bench.prompts import PromptTemplate, load_prompt
from crl_bench.providers.base import Provider
from crl_bench.providers.config import ModelConfig
from crl_bench.references.resolve import Catalogs
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.ledger import Ledger, LedgerEntry
from crl_bench.runs.missing import ExpectedRun
from crl_bench.runs.runner import (
    BatchItem,
    BatchSummary,
    build_key,
    deficiency_item,
    effective_max_tokens,
    model_item_id,
    run_batch,
)
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    ClassificationMappingOutput,
    Condition,
    ExtractedLetter,
    ExtractionOutput,
    ExtractionQuality,
    LetterRecord,
    RunRecord,
    SourceArchive,
    Task,
)

DEFAULT_SEED: Final = 20261010
T1_PROMPT: Final = "t1_extraction.v2"
T23_PROMPT: Final = "t2t3_classify_map_closed.v1"


class SelectionError(ValueError):
    """The pilot selection criteria cannot be met."""


# --- selection ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    letter_id: str
    archive: SourceArchive
    family_id: str
    letter_date: date
    text_source: str
    pages: int | None
    chars: int


def load_candidates(manifest_dir: Path, export: str) -> list[Candidate]:
    """Included, usable letters with a letter date, from the text-free manifests."""
    letters = {
        rec.letter_id: rec
        for rec in (
            LetterRecord.model_validate_json(line)
            for line in (manifest_dir / f"openfda-crl-{export}.jsonl")
            .read_text("utf-8")
            .splitlines()
        )
    }
    out: list[Candidate] = []
    quality_path = manifest_dir / f"extraction-{export}.jsonl"
    for line in quality_path.read_text("utf-8").splitlines():
        q = ExtractionQuality.model_validate_json(line)
        rec = letters.get(q.letter_id)
        if rec is None or rec.exclusion is not None or not q.usable or rec.letter_date is None:
            continue
        out.append(
            Candidate(
                q.letter_id,
                rec.source_archive,
                rec.family_id,
                rec.letter_date,
                q.text_source,
                q.pages,
                q.chars,
            )
        )
    return sorted(out, key=lambda c: c.letter_id)


def _take(
    pool: Sequence[Candidate],
    picked: list[Candidate],
    other: Sequence[Candidate],
    source: str | None,
    k: int,
    bucket: str,
) -> None:
    """Append the first ``k`` pool letters (of ``source`` text, any if None) from new families."""
    families = {c.family_id for c in (*picked, *other)}  # one per family across archives
    got = 0
    for c in pool:
        if got == k:
            break
        if c.family_id in families or (source is not None and c.text_source != source):
            continue
        picked.append(c)
        families.add(c.family_id)
        got += 1
    if got < k:
        raise SelectionError(f"{bucket}: only {got} of {k} letters available")


def select_letters(cands: Sequence[Candidate], n: int, seed: int) -> list[Candidate]:
    """``n/2`` letters per archive, at most one per family, seeded. In the approved archive at
    least ``min(2, n/4)`` come from each text source (D-013: text source is confounded with
    archive, so the pilot must exercise both)."""
    if n < 2 or n % 2:
        raise SelectionError(f"n must be a positive even number, got {n}")
    per = n // 2
    min_each = min(2, per // 2)
    rng = random.Random(seed)  # noqa: S311 - sampling, not security
    chosen: list[Candidate] = []
    for archive in (SourceArchive.APPROVED, SourceArchive.UNAPPROVED):
        pool = sorted((c for c in cands if c.archive is archive), key=lambda c: c.letter_id)
        rng.shuffle(pool)
        picked: list[Candidate] = []
        if archive is SourceArchive.APPROVED:
            for source in ("openfda", "pdf"):
                _take(pool, picked, chosen, source, min_each, source)
        _take(pool, picked, chosen, None, per - len(picked), archive.value)
        chosen.extend(picked)
    return sorted(chosen, key=lambda c: c.letter_id)


def selection_payload(
    chosen: Sequence[Candidate], n: int, seed: int, export: str
) -> dict[str, object]:
    by_archive = Counter(c.archive.value for c in chosen)
    by_source = Counter((c.archive.value, c.text_source) for c in chosen)
    return {
        "export": export,
        "seed": seed,
        "n": n,
        "criteria": {
            "pool": "included, usable (extraction quality manifest) letters with a letter date",
            "per_archive": n // 2,
            "max_per_family": 1,
            "approved_min_per_text_source": min(2, n // 4),
            "rng": "random.Random(seed) over the pool sorted by letter_id, archives in the order "
            "approved, unapproved",
        },
        "counts": {
            "by_archive": dict(sorted(by_archive.items())),
            "by_archive_and_text_source": {
                f"{a}/{s}": v for (a, s), v in sorted(by_source.items())
            },
        },
        "letter_ids": [c.letter_id for c in chosen],
        "strata": {c.letter_id: f"{c.archive.value}/{c.text_source}" for c in chosen},
    }


def write_selection(path: Path, payload: dict[str, object]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_selection(path: Path) -> dict[str, str]:
    """letter_id -> "archive/text_source", in selection order."""
    data = json.loads(path.read_text("utf-8"))
    return {str(i): str(data["strata"][i]) for i in data["letter_ids"]}


GOLD_ANCHOR_PREFIX: Final = "crl-nda210605"  # many deficiencies and a long openFDA-text letter


def gold_letters(strata: dict[str, str], seed: int, n: int = 3) -> list[str]:
    """Letters to hand-segment, stratified: the anchor letter, one other approved/openFDA-text
    letter and one unapproved letter (seeded choices), not simply the first ids."""
    rng = random.Random(seed)  # noqa: S311 - sampling, not security
    ids = sorted(strata)
    picked = [i for i in ids if i.startswith(GOLD_ANCHOR_PREFIX)][:1]
    for want in ("approved/openfda", "unapproved/"):
        pool = [i for i in ids if i not in picked and strata[i].startswith(want)]
        if pool and len(picked) < n:
            picked.append(rng.choice(pool))
    rest = [i for i in ids if i not in picked]
    rng.shuffle(rest)
    return sorted(picked + rest[: max(0, n - len(picked))])[:n]


def load_letter_texts(interim_dir: Path, export: str, letter_ids: Iterable[str]) -> dict[str, str]:
    want = set(letter_ids)
    out: dict[str, str] = {}
    path = interim_dir / "letters" / export / "extracted.jsonl"
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = ExtractedLetter.model_validate_json(line)
            if row.letter_id in want:
                out[row.letter_id] = row.text
    missing = want - out.keys()
    if missing:
        raise SelectionError(f"no canonical text for {sorted(missing)}")
    return out


# --- the run --------------------------------------------------------------------------------


@dataclass(frozen=True)
class PilotRun:
    candidates: list[Candidate]  # the selected letters, sorted by letter_id
    texts: dict[str, str]
    cfg: ModelConfig
    model_version: str
    trials: int
    t1_template: PromptTemplate
    t23_template: PromptTemplate
    t1_records: dict[tuple[str, int], RunRecord]  # (letter_id, trial) -> cached record
    t23_records: dict[tuple[str, int], RunRecord]  # (item_id, trial)
    t1_summary: BatchSummary
    t23_summary: BatchSummary
    ledger_entries: list[LedgerEntry]  # calls made for exactly these run keys
    deficiency_letters: dict[str, str]  # item_id -> letter_id
    deficiency_texts: dict[str, str]  # item_id -> the quote the model was given
    excluded: dict[str, str]  # letter_id -> reason, no T1 result (e.g. context overflow)


def _seed(cfg: ModelConfig, trial: int) -> int | None:
    return None if cfg.params.seed is None else cfg.params.seed + trial


def _parse_t1(rec: RunRecord) -> ExtractionOutput | None:
    if rec.status != "ok" or rec.raw_response is None:
        return None
    return ExtractionOutput.model_validate_json(rec.raw_response)


def _lookup_records(
    store: RunStore,
    cfg: ModelConfig,
    template: PromptTemplate,
    task: Task,
    items: Sequence[BatchItem],
    trials: int,
    version: str,
    output_model: type[BaseModel],
) -> dict[tuple[str, int], RunRecord]:
    """Cached records of ``items`` (closed-book) for every trial that has one."""
    out: dict[tuple[str, int], RunRecord] = {}
    for item in items:
        for trial in range(trials):
            key = build_key(
                cfg,
                template,
                task,
                Condition.CLOSED_BOOK,
                item.item_id,
                item.fields,
                version,
                trial,
                _seed(cfg, trial),
                output_model,
            )
            rec = store.get(key)
            if rec is not None:
                out[(item.item_id, trial)] = rec
    return out


def _t23_items(
    chosen: Sequence[Candidate], t1_records: dict[tuple[str, int], RunRecord]
) -> tuple[list[BatchItem], dict[str, str], dict[str, str]]:
    """One ``#d`` item per deficiency of each letter's first-trial T1 output."""
    items: list[BatchItem] = []
    letters: dict[str, str] = {}
    texts: dict[str, str] = {}
    for c in chosen:
        rec = t1_records.get((c.letter_id, 0))
        out = None if rec is None else _parse_t1(rec)
        if out is None:
            continue
        for idx, d in enumerate(out.deficiencies, 1):
            item_id = model_item_id(c.letter_id, idx)
            items.append(deficiency_item(item_id, d.quote))
            letters[item_id] = c.letter_id
            texts[item_id] = d.quote
    return items, letters, texts


def _ledger_for(
    store: RunStore,
    cfg: ModelConfig,
    version: str,
    trials: int,
    specs: Sequence[tuple[PromptTemplate, Task, Sequence[BatchItem], type[BaseModel]]],
) -> list[LedgerEntry]:
    """Ledger entries of calls made for exactly these run keys."""
    keys: set[str] = set()
    for template, task, items, output_model in specs:
        for item in items:
            for trial in range(trials):
                keys.add(
                    cache_key(
                        build_key(
                            cfg,
                            template,
                            task,
                            Condition.CLOSED_BOOK,
                            item.item_id,
                            item.fields,
                            version,
                            trial,
                            _seed(cfg, trial),
                            output_model,
                        )
                    )
                )
    return [e for e in Ledger(store.ledger.directory).entries() if e.cache_key in keys]


def run_pilot(
    provider: Provider,
    cfg: ModelConfig,
    chosen: Sequence[Candidate],
    texts: dict[str, str],
    store: RunStore,
    trials: int,
    progress: Callable[[str], None] | None = print,
    prompts_dir: Path | None = None,
    t1_prompt: str = T1_PROMPT,
) -> PilotRun:
    """T1 on every letter, then closed-book T2+T3 on each deficiency of the first trial's T1."""
    version = provider.resolve_model_version()
    t1_template = load_prompt(t1_prompt, prompts_dir)
    t23_template = load_prompt(T23_PROMPT, prompts_dir)

    t1_items = [BatchItem(c.letter_id, {"letter_text": texts[c.letter_id]}) for c in chosen]
    t1_summary = run_batch(
        provider,
        cfg,
        t1_template,
        Task.T1_EXTRACTION,
        Condition.CLOSED_BOOK,
        t1_items,
        ExtractionOutput,
        trials,
        store,
        progress,
    )
    t1_records = _lookup_records(
        store, cfg, t1_template, Task.T1_EXTRACTION, t1_items, trials, version, ExtractionOutput
    )
    t23_items, deficiency_letters, deficiency_texts = _t23_items(chosen, t1_records)
    t23_summary = run_batch(
        provider,
        cfg,
        t23_template,
        Task.T2_CLASSIFICATION,
        Condition.CLOSED_BOOK,
        t23_items,
        ClassificationMappingOutput,
        trials,
        store,
        progress,
    )
    t23_records = _lookup_records(
        store,
        cfg,
        t23_template,
        Task.T2_CLASSIFICATION,
        t23_items,
        trials,
        version,
        ClassificationMappingOutput,
    )
    entries = _ledger_for(
        store,
        cfg,
        version,
        trials,
        (
            (t1_template, Task.T1_EXTRACTION, t1_items, ExtractionOutput),
            (t23_template, Task.T2_CLASSIFICATION, t23_items, ClassificationMappingOutput),
        ),
    )
    excluded = {
        item_id: short(reason)
        for item_id, _trial, reason in t1_summary.errors
        if (item_id, 0) not in t1_records
    }
    return PilotRun(
        candidates=list(chosen),
        texts=texts,
        cfg=cfg,
        model_version=version,
        trials=trials,
        t1_template=t1_template,
        t23_template=t23_template,
        t1_records=t1_records,
        t23_records=t23_records,
        t1_summary=t1_summary,
        t23_summary=t23_summary,
        ledger_entries=entries,
        deficiency_letters=deficiency_letters,
        deficiency_texts=deficiency_texts,
        excluded=excluded,
    )


def expected_pilot_runs(
    letter_ids: Sequence[str],
    model: str,
    model_version: str,
    trials: int,
    cache: ResponseCache,
    t1_prompt: str = T1_PROMPT,
    prompts_dir: Path | None = None,
    texts: Mapping[str, str] | None = None,
) -> list[ExpectedRun]:
    """Every (item, trial) a complete pilot of this model version has: T1 per letter, T2+T3 per
    deficiency.

    T2+T3 items come from each letter's first-trial T1 record of exactly ``model_version``, and
    carry the input hash of the quote that record holds, so a record made from an edited quote
    is missing. T1 input hashes are checked when ``texts`` (letter texts) are given. A letter
    whose T1 is missing contributes only its T1 runs.
    """
    t1_sha = load_prompt(t1_prompt, prompts_dir).sha256
    t23_sha = load_prompt(T23_PROMPT, prompts_dir).sha256
    wanted = set(letter_ids)
    quotes: dict[str, list[str]] = {}
    for rec in cache.iter_records():
        k = rec.key
        if (
            k.task is Task.T1_EXTRACTION
            and k.model == model
            and k.model_version == model_version
            and k.prompt_sha256 == t1_sha
            and k.item_id in wanted
            and k.trial_id == 0
            and k.item_id not in quotes
        ):
            out = _parse_t1(rec)
            if out is not None:
                quotes[k.item_id] = [d.quote for d in out.deficiencies]
    expected = [
        ExpectedRun(
            lid,
            Task.T1_EXTRACTION,
            Condition.CLOSED_BOOK,
            model,
            t,
            model_version,
            t1_sha,
            None if texts is None else _input_sha({"letter_text": texts[lid]}),
        )
        for lid in letter_ids
        for t in range(trials)
    ]
    expected += [
        ExpectedRun(
            model_item_id(lid, i),
            Task.T2_CLASSIFICATION,
            Condition.CLOSED_BOOK,
            model,
            t,
            model_version,
            t23_sha,
            _input_sha(deficiency_item(model_item_id(lid, i), q).fields),
        )
        for lid in letter_ids
        for i, q in enumerate(quotes.get(lid, []), 1)
        for t in range(trials)
    ]
    return expected


def _input_sha(fields: Mapping[str, str]) -> str:
    return sha256_text(canonical_json(dict(fields)))


class OfflineIncompleteError(ValueError):
    """The cache cannot render the pilot offline: records are missing or the version is unclear."""


def discover_model_version(
    cache: ResponseCache, model: str, t1_template: PromptTemplate, letter_ids: Sequence[str]
) -> str:
    """The model_version of the cached T1 records for this alias, prompt and selection.

    Shared by ``pilot --offline`` and ``runs missing``: refuses when there are none or several.
    """
    wanted = set(letter_ids)
    versions = {
        r.key.model_version
        for r in cache.iter_records()
        if r.key.model == model
        and r.key.task is Task.T1_EXTRACTION
        and r.key.condition is Condition.CLOSED_BOOK
        and r.key.prompt_sha256 == t1_template.sha256
        and r.key.item_id in wanted
        and r.status != "error"
    }
    if not versions:
        raise OfflineIncompleteError(
            f"no cached T1 records for model {model!r} and prompt {t1_template.name}: "
            f"missing letters {sorted(wanted)}"
        )
    if len(versions) > 1:
        raise OfflineIncompleteError(
            f"cached T1 records for {model!r} carry several model versions {sorted(versions)}; "
            "pass --model-version"
        )
    return next(iter(versions))


def run_pilot_offline(
    cfg: ModelConfig,
    chosen: Sequence[Candidate],
    texts: dict[str, str],
    store: RunStore,
    trials: int,
    prompts_dir: Path | None = None,
    t1_prompt: str = T1_PROMPT,
    model_version: str | None = None,
) -> PilotRun:
    """The pilot as ``run_pilot`` would return it with a warm cache, with no provider.

    The model_version comes from the cached records. Raises ``OfflineIncompleteError`` naming
    every missing (item, trial) when the cache does not cover the selection (an ``error``
    record counts as missing).
    """
    t1_template = load_prompt(t1_prompt, prompts_dir)
    t23_template = load_prompt(T23_PROMPT, prompts_dir)
    version = model_version or discover_model_version(
        store.cache, cfg.name, t1_template, [c.letter_id for c in chosen]
    )
    t1_items = [BatchItem(c.letter_id, {"letter_text": texts[c.letter_id]}) for c in chosen]
    t1_records = _lookup_records(
        store, cfg, t1_template, Task.T1_EXTRACTION, t1_items, trials, version, ExtractionOutput
    )
    t23_items, deficiency_letters, deficiency_texts = _t23_items(chosen, t1_records)
    t23_records = _lookup_records(
        store,
        cfg,
        t23_template,
        Task.T2_CLASSIFICATION,
        t23_items,
        trials,
        version,
        ClassificationMappingOutput,
    )
    missing = [
        f"{item.item_id} ({label}, trial {t})"
        for label, items, recs in (("T1", t1_items, t1_records), ("T2+T3", t23_items, t23_records))
        for item in items
        for t in range(trials)
        if (item.item_id, t) not in recs or recs[(item.item_id, t)].status == "error"
    ]
    if missing:
        raise OfflineIncompleteError(
            f"cache is incomplete for this selection ({len(missing)} missing): "
            + ", ".join(missing)
        )
    entries = _ledger_for(
        store,
        cfg,
        version,
        trials,
        (
            (t1_template, Task.T1_EXTRACTION, t1_items, ExtractionOutput),
            (t23_template, Task.T2_CLASSIFICATION, t23_items, ClassificationMappingOutput),
        ),
    )
    return PilotRun(
        candidates=list(chosen),
        texts=texts,
        cfg=cfg,
        model_version=version,
        trials=trials,
        t1_template=t1_template,
        t23_template=t23_template,
        t1_records=t1_records,
        t23_records=t23_records,
        t1_summary=BatchSummary(),
        t23_summary=BatchSummary(),
        ledger_entries=entries,
        deficiency_letters=deficiency_letters,
        deficiency_texts=deficiency_texts,
        excluded={},
    )


# --- the report ---------------------------------------------------------------------------


def reference_rows(
    run: PilotRun, catalogs: Catalogs, headings: dict[str, str]
) -> tuple[list[RefRow], int]:
    """Resolve every model-produced reference on its letter's date (never ``on=None``)."""
    dates = {c.letter_id: c.letter_date for c in run.candidates}
    inputs: list[RefInput] = []
    for (item_id, _trial), rec in sorted(run.t23_records.items()):
        if rec.status != "ok" or rec.raw_response is None:
            continue
        letter_id = run.deficiency_letters[item_id]
        out = ClassificationMappingOutput.model_validate_json(rec.raw_response)
        inputs.extend(
            RefInput(
                letter_id, item_id, run.deficiency_texts[item_id], r.reference, dates[letter_id]
            )
            for r in out.references
        )
    return analyze_references(inputs, catalogs, headings), len(inputs)


def _record_row(rec: RunRecord, letter_id: str, **content: object) -> RecordRow:
    k = rec.key
    return RecordRow.model_validate(
        {
            "task": k.task,
            "condition": k.condition,
            "item_id": k.item_id,
            "model": k.model,
            "model_version": k.model_version,
            "prompt_sha256": k.prompt_sha256,
            "input_sha256": k.input_sha256,
            "output_schema_sha256": k.output_schema_sha256,
            "params": k.params,
            "trial_id": k.trial_id,
            "cache_key": rec.cache_key,
            "letter_id": letter_id,
            "status": rec.status,
            "repaired": rec.repaired,
            "reason": short(rec.error_reason or "-"),
            **content,
        }
    )


def _t1_row(run: PilotRun, letter_id: str, rec: RunRecord) -> RecordRow:
    out = _parse_t1(rec)
    if out is None:
        return _record_row(rec, letter_id)
    quotes = []
    for d in out.deficiencies:
        m = match_quote(d.quote, run.texts[letter_id])
        quotes.append(QuoteRow(tier=m.tier, flags=list(m.flags), start=m.start, end=m.end))
    return _record_row(
        rec,
        letter_id,
        abstain=bool(out.abstain_reason),
        n_deficiencies=len(out.deficiencies),
        quotes=[q.model_dump() for q in quotes],
    )


def _t23_row(
    run: PilotRun,
    letter_id: str,
    item_id: str,
    rec: RunRecord,
    catalogs: Catalogs,
    headings: dict[str, str],
) -> RecordRow:
    if rec.status != "ok" or rec.raw_response is None:
        return _record_row(rec, letter_id)
    out = ClassificationMappingOutput.model_validate_json(rec.raw_response)
    on = next(c.letter_date for c in run.candidates if c.letter_id == letter_id)
    rows = analyze_references(
        [
            RefInput(letter_id, item_id, run.deficiency_texts[item_id], r.reference, on)
            for r in out.references
        ],
        catalogs,
        headings,
    )
    return _record_row(
        rec,
        letter_id,
        abstain=out.abstain_reason is not None,
        primary_category=out.primary_category.value,
        secondary_category=None if out.secondary_category is None else out.secondary_category.value,
        confidence=out.confidence,
        n_refs=len(out.references),
        references=[
            RefRowModel(
                raw=r.raw[:MAX_REASON_CHARS],
                kind=r.kind,
                status=r.status,
                reason=r.reason,
                flags=list(r.flags),
                via_fallback=r.via_fallback,
            ).model_dump()
            for r in rows
        ],
    )


def build_scored(
    run: PilotRun,
    catalogs: Catalogs,
    export: str,
    seed: int,
    cfr_headings: dict[str, str] | None = None,
) -> ScoredFixture:
    """The text-free scored fixture of a run: every number the report prints, no text."""
    cfg = run.cfg
    headings = cfr_headings or {}
    records = [_t1_row(run, item_id, rec) for (item_id, _t), rec in run.t1_records.items()]
    records += [
        _t23_row(run, run.deficiency_letters[item_id], item_id, rec, catalogs, headings)
        for (item_id, _t), rec in run.t23_records.items()
    ]
    records.sort(key=lambda r: (r.task.value, r.item_id, r.trial_id))
    key_to_letter = {r.cache_key: lid for (lid, _t), r in run.t1_records.items()}
    ledger = sorted(
        (
            LedgerRow(
                task=e.task,
                call_kind=e.call_kind,
                letter_id=key_to_letter.get(e.cache_key),
                latency_s=e.latency_s,
                input_tokens=e.input_tokens,
                output_tokens=e.output_tokens,
                cost_usd=e.cost_usd,
            )
            for e in run.ledger_entries
        ),
        key=lambda r: (
            r.task,
            r.letter_id or "",
            r.call_kind,
            r.latency_s,
            r.input_tokens,
            r.output_tokens,
            r.cost_usd,
        ),
    )
    errors = sorted(
        (
            ErrorRow(task=label, item_id=item, trial=trial, reason=short(why))
            for label, summary in (("T1", run.t1_summary), ("T2+T3", run.t23_summary))
            for item, trial, why in summary.errors
        ),
        key=lambda e: (e.task, e.item_id, e.trial, e.reason),
    )
    versions = sorted(
        {r.key.model_version for r in (*run.t1_records.values(), *run.t23_records.values())}
        | {run.model_version}
    )
    meta = MetaRow(
        name=cfg.name,
        model=cfg.model,
        temperature=cfg.params.temperature,
        seed=cfg.params.seed,
        trials=run.trials,
        export=export,
        selection_seed=seed,
        t1_max_tokens=effective_max_tokens(cfg, Task.T1_EXTRACTION),
        t23_max_tokens=effective_max_tokens(cfg, Task.T2_CLASSIFICATION),
        context_window=cfg.context_window,
        t1_prompt=run.t1_template.name,
        t1_prompt_sha256=run.t1_template.sha256,
        t23_prompt=run.t23_template.name,
        t23_prompt_sha256=run.t23_template.sha256,
        model_versions=versions,
        n_deficiency_items=len(run.deficiency_letters),
    )
    letters = [
        LetterRow(
            letter_id=c.letter_id,
            archive=c.archive.value,
            text_source=c.text_source,
            chars=c.chars,
            pages=c.pages,
            excluded=run.excluded.get(c.letter_id),
        )
        for c in run.candidates
    ]
    return ScoredFixture(meta=meta, letters=letters, records=records, errors=errors, ledger=ledger)


def render_report(
    run: PilotRun,
    catalogs: Catalogs,
    export: str,
    seed: int,
    cfr_headings: dict[str, str] | None = None,
) -> str:
    return render_scored(build_scored(run, catalogs, export, seed, cfr_headings))


def report_name(model: str, t1_prompt: str) -> str:
    """The v1 report keeps its original name; a later T1 prompt adds a ``-t1vN`` suffix."""
    version = t1_prompt.rsplit(".", 1)[-1]
    return f"pilot-{model}.md" if version == "v1" else f"pilot-{model}-t1{version}.md"


def write_report(path: Path, text: str) -> None:
    atomic_write_text(path, finalize(text))
