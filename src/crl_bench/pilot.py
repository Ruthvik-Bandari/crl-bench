"""Week-1 pilot: select letters, run T1 then closed-book T2+T3 on each deficiency, and write a
text-free, deterministic report (aggregates and letter ids only).

Everything here is deterministic given the seed and the cache: selection uses a seeded RNG, the
report has no timestamps, and every table is sorted. A re-run with a warm cache makes no calls
and rewrites a byte-identical report.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean, median
from typing import Final

from pydantic import BaseModel

from crl_bench.evaluation.quotes import FLAGS, match_quote
from crl_bench.hashing import cache_key
from crl_bench.io import atomic_write_text
from crl_bench.pilot_refs import RefInput, RefRow, analyze_references
from crl_bench.prompts import PromptTemplate, load_prompt
from crl_bench.providers.base import Provider
from crl_bench.providers.config import ModelConfig
from crl_bench.references.resolve import Catalogs
from crl_bench.runs.ledger import Ledger, LedgerEntry
from crl_bench.runs.runner import (
    BatchItem,
    BatchSummary,
    build_key,
    effective_max_tokens,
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
SCHEMA_PASS_TARGET: Final = 0.95
TASK_LABEL: Final = {Task.T1_EXTRACTION: "T1", Task.T2_CLASSIFICATION: "T2+T3"}
PARAGRAPH_NOT_CHECKED: Final = "paragraph not checked"
MAX_REASON_CHARS: Final = 120


def paragraph_not_checked(status: str, reason: str) -> bool:
    """A resolved CFR cite whose paragraph was not verified. A letter dated before the part's
    eCFR history prefixes the clamped wording, so the marker ends the reason, not equals it."""
    return status == "resolved" and reason.endswith(PARAGRAPH_NOT_CHECKED)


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


# --- statistics helpers ---------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100); 0.0 for no values."""
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _pct(num: int, den: int) -> str:
    return "n/a" if den == 0 else f"{100 * num / den:.1f}% ({num}/{den})"


def _ws(text: str) -> str:
    return " ".join(text.split())


def _short(reason: str) -> str:
    one_line = " ".join(reason.split())
    return one_line if len(one_line) <= MAX_REASON_CHARS else one_line[:MAX_REASON_CHARS] + "..."


def _stats(values: Sequence[float], fmt: str = "{:.2f}") -> str:
    if not values:
        return "n/a"
    f = fmt.format
    return (
        f"mean {f(mean(values))}, median {f(median(values))}, "
        f"min {f(min(values))}, max {f(max(values))}"
    )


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

    def lookup(
        c: ModelConfig,
        t: PromptTemplate,
        task: Task,
        item: BatchItem,
        trial: int,
        output_model: type[BaseModel],
    ) -> RunRecord | None:
        key = build_key(
            c,
            t,
            task,
            Condition.CLOSED_BOOK,
            item.item_id,
            item.fields,
            version,
            trial,
            _seed(c, trial),
            output_model,
        )
        return store.get(key)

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
    t1_records: dict[tuple[str, int], RunRecord] = {}
    for item in t1_items:
        for trial in range(trials):
            rec = lookup(cfg, t1_template, Task.T1_EXTRACTION, item, trial, ExtractionOutput)
            if rec is not None:
                t1_records[(item.item_id, trial)] = rec

    t23_items: list[BatchItem] = []
    deficiency_letters: dict[str, str] = {}
    deficiency_texts: dict[str, str] = {}
    for c in chosen:
        rec = t1_records.get((c.letter_id, 0))
        out = None if rec is None else _parse_t1(rec)
        if out is None:
            continue
        for idx, d in enumerate(out.deficiencies, 1):
            item_id = f"{c.letter_id}#d{idx}"
            t23_items.append(BatchItem(item_id, {"deficiency_text": d.quote}))
            deficiency_letters[item_id] = c.letter_id
            deficiency_texts[item_id] = d.quote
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
    t23_records: dict[tuple[str, int], RunRecord] = {}
    for item in t23_items:
        for trial in range(trials):
            rec = lookup(
                cfg, t23_template, Task.T2_CLASSIFICATION, item, trial, ClassificationMappingOutput
            )
            if rec is not None:
                t23_records[(item.item_id, trial)] = rec

    keys: set[str] = set()
    for mc, t, task, items, model_out in (
        (cfg, t1_template, Task.T1_EXTRACTION, t1_items, ExtractionOutput),
        (cfg, t23_template, Task.T2_CLASSIFICATION, t23_items, ClassificationMappingOutput),
    ):
        for item in items:
            for trial in range(trials):
                keys.add(
                    cache_key(
                        build_key(
                            mc,
                            t,
                            task,
                            Condition.CLOSED_BOOK,
                            item.item_id,
                            item.fields,
                            version,
                            trial,
                            _seed(mc, trial),
                            model_out,
                        )
                    )
                )
    entries = [e for e in Ledger(store.ledger.directory).entries() if e.cache_key in keys]
    excluded = {
        item_id: _short(reason)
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


# --- the report -----------------------------------------------------------------------------


def _task_schema_table(
    name: str, records: Sequence[RunRecord], summary: BatchSummary
) -> tuple[list[str], bool]:
    """Rows for one task, and whether the 95% first-attempt target passed."""
    completed = [r for r in records if r.status in ("ok", "format_failure", "refusal")]
    first_pass = sum(r.status == "ok" and not r.repaired for r in completed)
    repaired = sum(r.repaired for r in completed)
    fail = sum(r.status == "format_failure" for r in completed)
    refusal = sum(r.status == "refusal" for r in completed)
    rate = first_pass / len(completed) if completed else 0.0
    passed = bool(completed) and rate >= SCHEMA_PASS_TARGET
    row = (
        f"| {name} | {len(completed)} | {_pct(first_pass, len(completed))} | "
        f"{'PASS' if passed else 'FAIL'} | {_pct(repaired, len(completed))} | {fail} | "
        f"{refusal} | {len(summary.errors)} |"
    )
    return [row], passed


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


def render_report(
    run: PilotRun,
    catalogs: Catalogs,
    export: str,
    seed: int,
    cfr_headings: dict[str, str] | None = None,
) -> str:
    cfg = run.cfg
    t1_recs = [r for _, r in sorted(run.t1_records.items())]
    t23_recs = [r for _, r in sorted(run.t23_records.items())]
    versions = sorted({r.key.model_version for r in (*t1_recs, *t23_recs)} | {run.model_version})
    lines: list[str] = []
    w = lines.append

    w(f"# Pilot report: {cfg.name}")
    w("")
    w("Aggregates and letter ids only; no letter text and no model text. Deterministic given the")
    w("cached runs (no timestamps, stable ordering).")
    w("")
    w("## Setup")
    w("")
    w(f"- model alias: `{cfg.name}`; served model: `{cfg.model}`")
    w(f"- model_version: {', '.join(f'`{v}`' for v in versions)}")
    w(
        f"- temperature {cfg.params.temperature}, seed {cfg.params.seed} (effective seed = seed + "
        f"trial_id), trials {run.trials}"
    )
    w(f"- letters export {export}; selection seed {seed}; {len(run.candidates)} letters")
    t1_budget = effective_max_tokens(cfg, Task.T1_EXTRACTION)
    t23_budget = effective_max_tokens(cfg, Task.T2_CLASSIFICATION)
    w(f"- max_tokens: T1 {t1_budget}, T2+T3 {t23_budget}; context window {cfg.context_window}")
    w(f"- prompt `{run.t1_template.name}` sha256 `{run.t1_template.sha256}`")
    w(f"- prompt `{run.t23_template.name}` sha256 `{run.t23_template.sha256}`")
    w("- cost: local model, no hosted API keys")
    w("")

    # schema validity
    w("## Schema validity (first attempt)")
    w("")
    w("Denominator: completed records (ok, format_failure, refusal); errors are listed apart. A")
    w("first-attempt pass is status ok without the repair call. Target: 95%.")
    w("")
    w(
        "| task | records | first-attempt pass | vs 95% | repaired | format failures "
        "| refusals | errors |"
    )
    w("|---|---|---|---|---|---|---|---|")
    t1_rows, t1_pass = _task_schema_table("T1 extraction", t1_recs, run.t1_summary)
    t23_rows, t23_pass = _task_schema_table("T2+T3 closed-book", t23_recs, run.t23_summary)
    lines.extend(t1_rows + t23_rows)
    w("")
    reasons: Counter[tuple[str, str, str]] = Counter()
    for task_name, recs in (("T1", t1_recs), ("T2+T3", t23_recs)):
        for r in recs:
            if r.status != "ok" or r.repaired:
                reasons[
                    (
                        task_name,
                        r.status + (" (repaired)" if r.repaired else ""),
                        _short(r.error_reason or "-"),
                    )
                ] += 1
    for task_name, summ in (("T1", run.t1_summary), ("T2+T3", run.t23_summary)):
        for _item, _trial, why in summ.errors:
            reasons[(task_name, "error", _short(why))] += 1
    w("Non-clean outcomes by reason:")
    w("")
    if reasons:
        w("| task | status | reason | count |")
        w("|---|---|---|---|")
        for (task_name, status, why), n in sorted(reasons.items()):
            w(f"| {task_name} | {status} | {why.replace('|', '/')} | {n} |")
    else:
        w("none")
    w("")

    # per-letter
    w("## Letters")
    w("")
    w(
        "| letter_id | archive | text_source | chars | pages | T1 status | deficiencies | "
        "tier 1 | tier 2 | tier 2h | tier 3 | no match | max input tokens |"
    )
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    counts: list[int] = []
    tiers: Counter[str] = Counter()
    flag_counts: Counter[str] = Counter()
    pages = [c.pages for c in run.candidates if c.pages is not None]
    tokens_by_letter: dict[str, int] = {}
    key_to_letter = {r.cache_key: lid for (lid, _t), r in run.t1_records.items()}
    for e in run.ledger_entries:
        letter = key_to_letter.get(e.cache_key)
        if letter is not None:
            tokens_by_letter[letter] = max(tokens_by_letter.get(letter, 0), e.input_tokens)
    for c in run.candidates:
        rec = run.t1_records.get((c.letter_id, 0))
        out = None if rec is None else _parse_t1(rec)
        if rec is None:
            status = "excluded" if c.letter_id in run.excluded else "error"
        else:
            status = rec.status
        n_def = len(out.deficiencies) if out is not None else 0
        per = Counter[str]()
        if out is not None:
            counts.append(n_def)
            for d in out.deficiencies:
                m = match_quote(d.quote, run.texts[c.letter_id])
                per[m.tier] += 1
                tiers[m.tier] += 1
                flag_counts.update(m.flags)
        dash = out is None
        w(
            f"| {c.letter_id} | {c.archive.value} | {c.text_source} | {c.chars} | "
            f"{c.pages if c.pages is not None else '-'} | {status} | "
            f"{'-' if dash else n_def} | "
            + " | ".join("-" if dash else str(per[t]) for t in ("1", "2", "2h", "3", "0"))
            + " | "
            f"{tokens_by_letter.get(c.letter_id, '-')} |"
        )
    w("")
    if run.excluded:
        w("Excluded letters (no T1 result; the prompt is never truncated to make it fit):")
        w("")
        for lid, why in sorted(run.excluded.items()):
            w(f"- {lid}: {why}")
        w("")
    w(f"- deficiencies per letter (trial 0, letters with a valid T1): {_stats(counts)}")
    w(
        f"- letters with zero deficiencies: {sum(n == 0 for n in counts)}; with an abstain_reason: "
        f"{sum(1 for r in t1_recs if (o := _parse_t1(r)) is not None and o.abstain_reason)}"
    )
    w(
        f"- pages per letter (PDF-sourced letters, {len(pages)} of {len(run.candidates)}): "
        f"{_stats([float(p) for p in pages], '{:.1f}')}"
    )
    w("")

    total_q = sum(tiers.values())
    w("## Extraction quality: verbatim quotes")
    w("")
    w("Each quote is matched against the letter text in tiers: 1 exact substring; 2 equal after")
    w("whitespace normalization; 2h equal after whole page-furniture lines (Reference ID,")
    w("application")
    w("number, Page N, agency name and address, www.fda.gov, footnote URL lines) are deleted from")
    w("both letter and quote (the span is mapped back to the original text and may contain such")
    w("lines); 3 not verbatim but explained by a flagged model behavior; no match.")
    w("**Verbatim means tier 1, 2 or 2h** (one contiguous span of the letter, up to whitespace and")
    w("page furniture). Tier 3 flags: ellipsis (text skipped with an ellipsis the letter lacks),")
    w("header_stitch (a page header or footer inline), redaction_drop (a FOIA marker dropped),")
    w("escape_artifact (a literal backslash-n), and, when at least 95% of the quote's tokens occur")
    w("in order within one letter window: ocr_repair (words changed), elision (letter text")
    w("silently skipped), punctuation (only punctuation differs).")
    w("")
    w(f"- quotes: {total_q}")
    w(f"- tier 1 exact: {_pct(tiers['1'], total_q)}")
    w(f"- tier 2 whitespace-normalized: {_pct(tiers['2'], total_q)}")
    w(f"- tier 2h modulo page furniture: {_pct(tiers['2h'], total_q)}")
    w(f"- **verbatim (tiers 1, 2, 2h): {_pct(tiers['1'] + tiers['2'] + tiers['2h'], total_q)}**")
    w(f"- tier 3 (not verbatim): {_pct(tiers['3'], total_q)}")
    w(f"- no match: {_pct(tiers['0'], total_q)}")
    w(
        "- flags on tier 3 and no-match quotes (a quote can carry several): "
        + ", ".join(f"{f} {flag_counts[f]}" for f in FLAGS)
    )
    w("")

    # T2+T3
    ok23 = [
        (item, ClassificationMappingOutput.model_validate_json(r.raw_response))
        for (item, _t), r in sorted(run.t23_records.items())
        if r.status == "ok" and r.raw_response is not None
    ]
    w("## T2+T3 closed-book")
    w("")
    w(
        f"- deficiencies classified: {len(run.deficiency_letters)} "
        f"({len(ok23)} valid outputs across {run.trials} trial(s))"
    )
    cat = Counter(o.primary_category.value for _, o in ok23)
    w(f"- abstentions (abstain_reason set): {sum(o.abstain_reason is not None for _, o in ok23)}")
    w(f"- with a secondary category: {sum(o.secondary_category is not None for _, o in ok23)}")
    conf = [o.confidence for _, o in ok23]
    w(f"- confidence: {_stats(conf, '{:.3f}')}; <= 0.2: {sum(c <= 0.2 for c in conf)}")
    w("")
    w("| primary category | count |")
    w("|---|---|")
    for name, n in sorted(cat.items(), key=lambda kv: (-kv[1], kv[0])):
        w(f"| {name} | {n} |")
    w("")

    # references
    rows, total_refs = reference_rows(run, catalogs, cfr_headings or {})
    w("## References (model-produced, resolved on each letter's date)")
    w("")
    w(
        f"- reference strings emitted: {total_refs}; citation rows: {len(rows)} (a string can give "
        f"zero or several rows; these are row counts, not counts of references that resolved). "
        f"{sum(r.via_fallback for r in rows)} rows come from `resolve_text`, used when "
        "`resolve_all` finds no citation in a bare title."
    )
    w(
        '- CFR "paragraph not checked" (the section exists, its paragraph was not verified) is '
        "its own column, not part of `resolved`."
    )
    w(
        "- `unverifiable`: a closed-book FDA guidance title, or an ICH code, that is not in the "
        "catalog. The guidance catalog is current-only and the model is closed-book, so such a "
        "string may be invented, a paraphrase of a real title, generic, or real but withdrawn; "
        "only the human audit (`annotation/pilot-reference-audit.csv`) can tell. Automated "
        "`verified_invalid` covers only CFR sections and ICH codes beyond the family range."
    )
    w("")
    w(
        "| kind | resolved | resolved, paragraph not checked (CFR) | ambiguous | unresolved | "
        "unverifiable | verified_invalid | rows |"
    )
    w("|---|---|---|---|---|---|---|---|")
    for kind in ("cfr", "ich", "fda_guidance", "statute"):
        k = [r for r in rows if r.kind == kind]
        pnc = sum(paragraph_not_checked(r.status, r.reason) for r in k)
        res = sum(r.status == "resolved" for r in k) - pnc
        cells = [
            sum(r.status == st for r in k)
            for st in ("ambiguous", "unresolved", "unverifiable", "verified_invalid")
        ]
        w(f"| {kind} | {res} | {pnc} | " + " | ".join(map(str, cells)) + f" | {len(k)} |")
    w("")
    w("Automated flags (rows; a flag does not decide validity):")
    w("")
    for flag, note in (
        (
            "copied_from_input",
            "the reference string occurs in the deficiency text given to the model",
        ),
        (
            "code_title_mismatch",
            'a "CODE: title" string whose title has difflib similarity < 0.5 to the catalog title',
        ),
    ):
        w(f"- {flag}: {sum(flag in r.flags for r in rows)} ({note})")
    w("- post_dated: not checkable; the ICH catalog records no publication dates")
    w("")
    w(
        "`resolved` means only that the identifier exists on the letter date, not that it is "
        "relevant or correct; `code_title_mismatch` and `copied_from_input` rows sit inside "
        "`resolved`. H1 (retrieval lowers nonexistent citations) can be tested automatically "
        "only for CFR; ICH and guidance require the manual audit."
    )
    w("")

    # cost and latency
    ents = run.ledger_entries
    lat = [e.latency_s for e in ents]
    w("## Cost, latency, tokens")
    w("")
    w(
        f"- ledgered calls for these runs: {len(ents)} "
        f"(primary {sum(e.call_kind == 'primary' for e in ents)}, "
        f"repair {sum(e.call_kind == 'repair' for e in ents)})"
    )
    w("- percentiles use linear interpolation between order statistics")
    w(f"- latency per call: p50 {percentile(lat, 50):.1f}s, p95 {percentile(lat, 95):.1f}s")
    for task in (Task.T1_EXTRACTION, Task.T2_CLASSIFICATION):
        tl = [e.latency_s for e in ents if e.task == task.value]
        w(
            f"  - {TASK_LABEL[task]}: {len(tl)} calls, p50 {percentile(tl, 50):.1f}s, "
            f"p95 {percentile(tl, 95):.1f}s"
        )
    w(
        f"- total tokens: input {sum(e.input_tokens for e in ents)}, "
        f"output {sum(e.output_tokens for e in ents)}"
    )
    w(f"- cost: ${sum(e.cost_usd for e in ents):.2f}")
    window = cfg.context_window
    if window is not None:
        for task, mt in (
            (Task.T1_EXTRACTION, effective_max_tokens(cfg, Task.T1_EXTRACTION)),
            (Task.T2_CLASSIFICATION, effective_max_tokens(cfg, Task.T2_CLASSIFICATION)),
        ):
            mx = max((e.input_tokens for e in ents if e.task == task.value), default=0)
            w(
                f"- max input tokens, {TASK_LABEL[task]}: {mx} against the limit {window - mt} "
                f"(window {window} - max_tokens {mt})"
            )
    w("")
    w("## Verdict")
    w("")
    n_err1, n_err23 = len(run.t1_summary.errors), len(run.t23_summary.errors)
    w(f"- T1 first-attempt schema pass: {'PASS' if t1_pass else 'FAIL'} ({n_err1} errors excluded)")
    w(
        f"- T2+T3 first-attempt schema pass: {'PASS' if t23_pass else 'FAIL'} "
        f"({n_err23} errors excluded)"
    )
    return "\n".join(lines) + "\n"


def report_name(model: str, t1_prompt: str) -> str:
    """The v1 report keeps its original name; a later T1 prompt adds a ``-t1vN`` suffix."""
    version = t1_prompt.rsplit(".", 1)[-1]
    return f"pilot-{model}.md" if version == "v1" else f"pilot-{model}-t1{version}.md"


def write_report(path: Path, text: str) -> None:
    atomic_write_text(path, re.sub(r"[ \t]+\n", "\n", text))
