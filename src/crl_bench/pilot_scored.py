"""The text-free scored fixture of a pilot run, and the report rendered from it.

One JSONL file per (model, T1 prompt) holds everything the pilot report tables need, with no
letter text and no model prose (reference strings are kept, cut to 120 characters, exactly as in
the audit CSV). Rows (``row`` field):

- ``meta``: one row; setup values the report prints (model alias, prompt shas, budgets, ...).
- ``letter``: one per selected letter (archive, text source, size, exclusion reason).
- ``record``: one per cached run record: the ``RunKey`` fields, status, repaired flag, a reason cut
  to 120 characters, and the scored content. T1 rows carry the abstain flag and, per quote, the
  match tier, flags and character offsets (offsets only, never the quote). T2+T3 rows carry the
  categories, confidence, abstain flag and the resolved reference rows (kind, status, reason,
  flags, raw <= 120, fallback).
- ``error``: one per error the runner returned (errors are uncached, so only a live run has any).
- ``ledger``: one per ledgered call (latency, tokens, cost) with the letter it belongs to for T1.

``render_scored`` is the only place the report is written: a live run, ``pilot --offline`` and
``pilot report-from-fixture`` all go through it, so their output is byte-identical by
construction. This module does not import ``crl_bench.pilot`` (which builds the fixture).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, median
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from crl_bench.evaluation.quotes import FLAGS
from crl_bench.io import atomic_write_text
from crl_bench.schemas import Condition, Task

FIXTURE_DIR: Final = Path("data/fixtures")
SCHEMA_VERSION: Final = 1
SCHEMA_PASS_TARGET: Final = 0.95
TASK_LABEL: Final = {Task.T1_EXTRACTION.value: "T1", Task.T2_CLASSIFICATION.value: "T2+T3"}
PARAGRAPH_NOT_CHECKED: Final = "paragraph not checked"
MAX_REASON_CHARS: Final = 120


def paragraph_not_checked(status: str, reason: str) -> bool:
    """A resolved CFR cite whose paragraph was not verified. A letter dated before the part's
    eCFR history prefixes the clamped wording, so the marker ends the reason, not equals it."""
    return status == "resolved" and reason.endswith(PARAGRAPH_NOT_CHECKED)


class FixtureError(ValueError):
    """The fixture file is missing rows, malformed, or of an unknown version."""


class _Row(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MetaRow(_Row):
    row: Literal["meta"] = "meta"
    schema_version: int = SCHEMA_VERSION
    name: str  # model alias
    model: str  # served model
    temperature: float
    seed: int | None
    trials: int
    export: str
    selection_seed: int
    t1_max_tokens: int
    t23_max_tokens: int
    context_window: int | None
    t1_prompt: str
    t1_prompt_sha256: str
    t23_prompt: str
    t23_prompt_sha256: str
    model_versions: list[str]
    n_deficiency_items: int  # T2+T3 items derived from the first trial's T1 output


class LetterRow(_Row):
    row: Literal["letter"] = "letter"
    letter_id: str
    archive: str
    text_source: str
    chars: int
    pages: int | None
    excluded: str | None = None  # reason (cut to 120 characters), no T1 result


class QuoteRow(_Row):
    tier: str
    flags: list[str]
    start: int | None
    end: int | None


class RefRowModel(_Row):
    raw: str  # <= 120 characters, as in the audit CSV
    kind: str
    status: str
    reason: str
    flags: list[str]
    via_fallback: bool


class RecordRow(_Row):
    row: Literal["record"] = "record"
    # RunKey fields
    task: Task
    condition: Condition
    item_id: str
    model: str
    model_version: str
    prompt_sha256: str
    input_sha256: str
    output_schema_sha256: str
    params: dict[str, float | int | str | bool | None]
    trial_id: int
    cache_key: str
    letter_id: str
    status: Literal["ok", "format_failure", "refusal", "error"]
    repaired: bool
    reason: str  # error_reason cut to 120 characters, "-" when none
    abstain: bool | None = None  # ok records only
    # T1 (ok records)
    n_deficiencies: int | None = None
    quotes: list[QuoteRow] | None = None
    # T2+T3 (ok records)
    primary_category: str | None = None
    secondary_category: str | None = None
    confidence: float | None = None
    n_refs: int | None = None
    references: list[RefRowModel] | None = None


class ErrorRow(_Row):
    row: Literal["error"] = "error"
    task: str  # "T1" or "T2+T3"
    item_id: str
    trial: int
    reason: str


class LedgerRow(_Row):
    row: Literal["ledger"] = "ledger"
    task: str  # ledger task value: "T1" or "T2"
    call_kind: Literal["primary", "repair"]
    letter_id: str | None  # T1 calls only
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float


class ScoredFixture(_Row):
    meta: MetaRow
    letters: list[LetterRow]
    records: list[RecordRow]
    errors: list[ErrorRow]
    ledger: list[LedgerRow]


# --- file format ----------------------------------------------------------------------------


def fixture_name(model: str, t1_prompt: str) -> str:
    return f"pilot-scored-{model}-t1{t1_prompt.rsplit('.', 1)[-1]}.jsonl"


def dumps_fixture(fx: ScoredFixture) -> str:
    rows: list[_Row] = [fx.meta, *fx.letters, *fx.records, *fx.errors, *fx.ledger]
    return "".join(r.model_dump_json() + "\n" for r in rows)


def write_fixture(path: Path, fx: ScoredFixture) -> None:
    atomic_write_text(path, dumps_fixture(fx))


def loads_fixture(text: str) -> ScoredFixture:
    meta: MetaRow | None = None
    letters: list[LetterRow] = []
    records: list[RecordRow] = []
    errors: list[ErrorRow] = []
    ledger: list[LedgerRow] = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            if line.startswith('{"row":"meta"'):
                meta = MetaRow.model_validate_json(line)
            elif line.startswith('{"row":"letter"'):
                letters.append(LetterRow.model_validate_json(line))
            elif line.startswith('{"row":"record"'):
                records.append(RecordRow.model_validate_json(line))
            elif line.startswith('{"row":"error"'):
                errors.append(ErrorRow.model_validate_json(line))
            elif line.startswith('{"row":"ledger"'):
                ledger.append(LedgerRow.model_validate_json(line))
            else:
                raise FixtureError(f"line {n}: unknown row kind")
        except ValidationError as exc:
            raise FixtureError(f"line {n}: invalid row ({exc.error_count()} errors)") from exc
    if meta is None:
        raise FixtureError("no meta row")
    if meta.schema_version != SCHEMA_VERSION:
        raise FixtureError(f"unsupported fixture schema_version {meta.schema_version}")
    return ScoredFixture(meta=meta, letters=letters, records=records, errors=errors, ledger=ledger)


def load_fixture(path: Path) -> ScoredFixture:
    try:
        return loads_fixture(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FixtureError(f"{path}: {exc}") from exc


# --- statistics helpers (shared with crl_bench.pilot) ---------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100); 0.0 for no values."""
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def pct(num: int, den: int) -> str:
    return "n/a" if den == 0 else f"{100 * num / den:.1f}% ({num}/{den})"


def short(reason: str) -> str:
    one_line = " ".join(reason.split())
    return one_line if len(one_line) <= MAX_REASON_CHARS else one_line[:MAX_REASON_CHARS] + "..."


def stats(values: Sequence[float], fmt: str = "{:.2f}") -> str:
    if not values:
        return "n/a"
    f = fmt.format
    return (
        f"mean {f(mean(values))}, median {f(median(values))}, "
        f"min {f(min(values))}, max {f(max(values))}"
    )


def finalize(text: str) -> str:
    """Trailing blanks stripped, as written to the committed report."""
    return re.sub(r"[ \t]+\n", "\n", text)


# --- the report -----------------------------------------------------------------------------


def _task_schema_row(name: str, recs: Sequence[RecordRow], n_errors: int) -> tuple[str, bool]:
    completed = [r for r in recs if r.status in ("ok", "format_failure", "refusal")]
    first_pass = sum(r.status == "ok" and not r.repaired for r in completed)
    repaired = sum(r.repaired for r in completed)
    fail = sum(r.status == "format_failure" for r in completed)
    refusal = sum(r.status == "refusal" for r in completed)
    rate = first_pass / len(completed) if completed else 0.0
    passed = bool(completed) and rate >= SCHEMA_PASS_TARGET
    row = (
        f"| {name} | {len(completed)} | {pct(first_pass, len(completed))} | "
        f"{'PASS' if passed else 'FAIL'} | {pct(repaired, len(completed))} | {fail} | "
        f"{refusal} | {n_errors} |"
    )
    return row, passed


def render_scored(fx: ScoredFixture) -> str:
    meta = fx.meta
    t1_recs = sorted(
        (r for r in fx.records if r.task is Task.T1_EXTRACTION),
        key=lambda r: (r.item_id, r.trial_id),
    )
    t23_recs = sorted(
        (r for r in fx.records if r.task is Task.T2_CLASSIFICATION),
        key=lambda r: (r.item_id, r.trial_id),
    )
    err = {t: [x for x in fx.errors if x.task == t] for t in ("T1", "T2+T3")}
    lines: list[str] = []
    w = lines.append

    w(f"# Pilot report: {meta.name}")
    w("")
    w("Aggregates and letter ids only; no letter text and no model text. Deterministic given the")
    w("cached runs (no timestamps, stable ordering).")
    w("")
    w("## Setup")
    w("")
    w(f"- model alias: `{meta.name}`; served model: `{meta.model}`")
    w(f"- model_version: {', '.join(f'`{v}`' for v in meta.model_versions)}")
    w(
        f"- temperature {meta.temperature}, seed {meta.seed} (effective seed = seed + "
        f"trial_id), trials {meta.trials}"
    )
    w(
        f"- letters export {meta.export}; selection seed {meta.selection_seed}; "
        f"{len(fx.letters)} letters"
    )
    w(
        f"- max_tokens: T1 {meta.t1_max_tokens}, T2+T3 {meta.t23_max_tokens}; "
        f"context window {meta.context_window}"
    )
    w(f"- prompt `{meta.t1_prompt}` sha256 `{meta.t1_prompt_sha256}`")
    w(f"- prompt `{meta.t23_prompt}` sha256 `{meta.t23_prompt_sha256}`")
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
    t1_row, t1_pass = _task_schema_row("T1 extraction", t1_recs, len(err["T1"]))
    t23_row, t23_pass = _task_schema_row("T2+T3 closed-book", t23_recs, len(err["T2+T3"]))
    lines.extend([t1_row, t23_row])
    w("")
    reasons: Counter[tuple[str, str, str]] = Counter()
    for task_name, recs in (("T1", t1_recs), ("T2+T3", t23_recs)):
        for r in recs:
            if r.status != "ok" or r.repaired:
                reasons[
                    (task_name, r.status + (" (repaired)" if r.repaired else ""), r.reason)
                ] += 1
    for task_name in ("T1", "T2+T3"):
        for x in err[task_name]:
            reasons[(task_name, "error", x.reason)] += 1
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
    pages = [c.pages for c in fx.letters if c.pages is not None]
    tokens_by_letter: dict[str, int] = {}
    for e in fx.ledger:
        if e.letter_id is not None:
            tokens_by_letter[e.letter_id] = max(
                tokens_by_letter.get(e.letter_id, 0), e.input_tokens
            )
    first_trial = {r.item_id: r for r in t1_recs if r.trial_id == 0}
    for c in fx.letters:
        rec = first_trial.get(c.letter_id)
        parsed = rec is not None and rec.quotes is not None
        status = rec.status if rec is not None else ("excluded" if c.excluded else "error")
        n_def = rec.n_deficiencies if rec is not None and parsed else 0
        per = Counter[str]()
        if rec is not None and rec.quotes is not None:
            counts.append(rec.n_deficiencies or 0)
            for q in rec.quotes:
                per[q.tier] += 1
                tiers[q.tier] += 1
                flag_counts.update(q.flags)
        dash = not parsed
        w(
            f"| {c.letter_id} | {c.archive} | {c.text_source} | {c.chars} | "
            f"{c.pages if c.pages is not None else '-'} | {status} | "
            f"{'-' if dash else n_def} | "
            + " | ".join("-" if dash else str(per[t]) for t in ("1", "2", "2h", "3", "0"))
            + " | "
            f"{tokens_by_letter.get(c.letter_id, '-')} |"
        )
    w("")
    excluded = {c.letter_id: c.excluded for c in fx.letters if c.excluded}
    if excluded:
        w("Excluded letters (no T1 result; the prompt is never truncated to make it fit):")
        w("")
        for lid, why in sorted(excluded.items()):
            w(f"- {lid}: {why}")
        w("")
    w(f"- deficiencies per letter (trial 0, letters with a valid T1): {stats(counts)}")
    w(
        f"- letters with zero deficiencies: {sum(n == 0 for n in counts)}; with an abstain_reason: "
        f"{sum(1 for r in t1_recs if r.abstain)}"
    )
    w(
        f"- pages per letter (PDF-sourced letters, {len(pages)} of {len(fx.letters)}): "
        f"{stats([float(p) for p in pages], '{:.1f}')}"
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
    w(f"- tier 1 exact: {pct(tiers['1'], total_q)}")
    w(f"- tier 2 whitespace-normalized: {pct(tiers['2'], total_q)}")
    w(f"- tier 2h modulo page furniture: {pct(tiers['2h'], total_q)}")
    w(f"- **verbatim (tiers 1, 2, 2h): {pct(tiers['1'] + tiers['2'] + tiers['2h'], total_q)}**")
    w(f"- tier 3 (not verbatim): {pct(tiers['3'], total_q)}")
    w(f"- no match: {pct(tiers['0'], total_q)}")
    w(
        "- flags on tier 3 and no-match quotes (a quote can carry several): "
        + ", ".join(f"{f} {flag_counts[f]}" for f in FLAGS)
    )
    w("")

    # T2+T3
    ok23 = [r for r in t23_recs if r.status == "ok" and r.confidence is not None]
    w("## T2+T3 closed-book")
    w("")
    w(
        f"- deficiencies classified: {meta.n_deficiency_items} "
        f"({len(ok23)} valid outputs across {meta.trials} trial(s))"
    )
    cat = Counter(r.primary_category for r in ok23)
    w(f"- abstentions (abstain_reason set): {sum(bool(r.abstain) for r in ok23)}")
    w(f"- with a secondary category: {sum(r.secondary_category is not None for r in ok23)}")
    conf = [r.confidence for r in ok23 if r.confidence is not None]
    w(f"- confidence: {stats(conf, '{:.3f}')}; <= 0.2: {sum(c <= 0.2 for c in conf)}")
    w("")
    w("| primary category | count |")
    w("|---|---|")
    for name, n in sorted(cat.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        w(f"| {name} | {n} |")
    w("")

    # references
    rows = [ref for r in ok23 for ref in (r.references or [])]
    total_refs = sum(r.n_refs or 0 for r in ok23)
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
    ents = fx.ledger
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
            f"  - {TASK_LABEL[task.value]}: {len(tl)} calls, p50 {percentile(tl, 50):.1f}s, "
            f"p95 {percentile(tl, 95):.1f}s"
        )
    w(
        f"- total tokens: input {sum(e.input_tokens for e in ents)}, "
        f"output {sum(e.output_tokens for e in ents)}"
    )
    w(f"- cost: ${sum(e.cost_usd for e in ents):.2f}")
    window = meta.context_window
    if window is not None:
        for task, mt in (
            (Task.T1_EXTRACTION, meta.t1_max_tokens),
            (Task.T2_CLASSIFICATION, meta.t23_max_tokens),
        ):
            mx = max((e.input_tokens for e in ents if e.task == task.value), default=0)
            w(
                f"- max input tokens, {TASK_LABEL[task.value]}: {mx} against the limit "
                f"{window - mt} (window {window} - max_tokens {mt})"
            )
    w("")
    w("## Verdict")
    w("")
    w(
        f"- T1 first-attempt schema pass: {'PASS' if t1_pass else 'FAIL'} "
        f"({len(err['T1'])} errors excluded)"
    )
    w(
        f"- T2+T3 first-attempt schema pass: {'PASS' if t23_pass else 'FAIL'} "
        f"({len(err['T2+T3'])} errors excluded)"
    )
    return "\n".join(lines) + "\n"
