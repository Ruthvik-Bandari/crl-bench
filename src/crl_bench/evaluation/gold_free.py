"""Gold-free citation validity on test letters that have no annotation (D-016 item 6).

Input: the T2+T3 ``#d`` records of a model on the unannotated test letters (test letters minus the
gold sample), selected by expected input hash exactly as the run report and the scorer do (stale
records are excluded and counted). Nothing here uses gold, so there is no accuracy, no Hit@k and
no recall: only properties checkable without a label.

- schema health: first-attempt pass, format-failure and refusal rates over completed records;
- citation status per kind (resolved on the letter date, ambiguous, unresolved, unverifiable,
  verified_invalid) and the nonexistent-citation rate, a lower bound (``H1_CAVEAT``);
- closed-book: passage ids the model made up (none were supplied);
- retrieval: the share of cited passage ids that are in the supplied passages, and the share of
  citing samples that cite an out-of-context id.

A gold-sample letter among the records is a hard error (``SampleLetterError``): the sample is the
annotated headline set, and a gold-free number on it would be a second, label-free look at it. The
command is C2-gated like every test-split operation: frozen gold, its tag, default inputs.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Final

from crl_bench.annotation.sample import sample_path
from crl_bench.annotation.split import load_split
from crl_bench.evaluation.agreement import N_RESAMPLES, cluster_bootstrap, fmt_ci, fmt_metric
from crl_bench.evaluation.retrieval_eval import DEFAULT_EXPORT
from crl_bench.evaluation.score import (
    H1_CAVEAT,
    RagSample,
    ScoreError,
    T3Sample,
    in_context_rate,
    nonexistent_rate,
    out_of_context_share,
    parse_t23,
    reference_rows_for,
    select_current,
    status_table_lines,
)
from crl_bench.hashing import sha256_text
from crl_bench.pilot import NoCachedVersionError, discover_model_version
from crl_bench.prompts import load_prompt
from crl_bench.references.resolve import Catalogs, load_catalogs
from crl_bench.retrieval.context import build_query
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.contexts import bundle_params, load_contexts, usable_bundles
from crl_bench.runs.execute import ExecuteError, load_run_texts
from crl_bench.runs.matrix import fields_sha256, resolve_letters, t1_trial0_records
from crl_bench.runs.runner import model_items
from crl_bench.schemas import (
    Condition,
    ContextBundle,
    LetterRecord,
    RunMatrix,
    RunRecord,
    Task,
)

BANNER: Final = "GOLD-FREE: no gold was used; test split, unannotated letters only"


class SampleLetterError(ScoreError):
    """A gold-sample letter is among the records: refused."""


def letter_of(item_id: str) -> str:
    return item_id.rsplit("#", 1)[0]


def gold_free_samples(
    records: Sequence[RunRecord],
    *,
    letter_info: Mapping[str, tuple[date | None, str]],
    sample_letters: frozenset[str],
    catalogs: Catalogs,
    bundles: Mapping[str, ContextBundle] | None = None,
) -> tuple[list[T3Sample], list[RagSample]]:
    """T3-shaped samples (gold left empty) and, with ``bundles``, in-context citation samples."""
    on_sample = sorted({letter_of(r.key.item_id) for r in records} & sample_letters)
    if on_sample:
        raise SampleLetterError(
            f"gold-sample letters among the records ({len(on_sample)}, e.g. {on_sample[:3]}); "
            "gold-free scoring is for the unannotated test letters only"
        )
    t3: list[T3Sample] = []
    rag: list[RagSample] = []
    for rec in records:
        if rec.status == "error":
            continue
        item_id = rec.key.item_id
        letter = letter_of(item_id)
        if letter not in letter_info:
            raise ScoreError(f"{item_id}: letter {letter} is not in the letters manifest")
        on, family = letter_info[letter]
        out = parse_t23(rec)
        r = reference_rows_for(out, on, catalogs)
        t3.append(
            T3Sample(
                item_id, letter, family, rec.key.trial_id, frozenset(), frozenset(),
                r.offers, r.rows, r.n_refs, r.n_fabricated_refs, r.n_fabricated_ids,
            )
        )  # fmt: skip
        if bundles is not None:
            context = set(bundles[item_id].passage_ids)
            cited = [c for ref in (out.references if out else []) for c in ref.citation_ids]
            rag.append(
                RagSample(
                    item_id, family, len(cited), sum(c in context for c in cited),
                    sum(c not in context for c in cited), None, None,
                )
            )  # fmt: skip
    return t3, rag


def _rate_line(
    name: str,
    samples: Sequence[T3Sample] | Sequence[RagSample],
    fn: Callable[..., float | None],
    n_resamples: int,
) -> str:
    clusters: dict[str, list[object]] = {}
    for s in samples:
        clusters.setdefault(s.family, []).append(s)
    ci = cluster_bootstrap(clusters, fn, n_resamples=n_resamples)
    return f"- {name}: {fmt_metric(fn(list(samples)))}; 95% CI {fmt_ci(ci)}"


def render_gold_free(
    *,
    model: str,
    version: str,
    condition: Condition,
    gold_version: str,
    prompt: str,
    prompt_sha: str,
    n_letters: int,
    records: Sequence[RunRecord],
    stale: int,
    expected: int,
    t3: Sequence[T3Sample],
    rag: Sequence[RagSample],
    no_bundle: int,
    n_resamples: int,
    t1_unchecked: bool = False,
) -> str:
    status = Counter(r.status for r in records)
    done = status["ok"] + status["format_failure"] + status["refusal"]
    first = sum(1 for r in records if r.status == "ok" and not r.repaired)
    out = [
        f"> **{BANNER}**",
        "",
        f"# Gold-free citation validity: {model} ({condition.value})",
        "",
        "Aggregates only: no letter text, no quotes, no per-item labels. There is no accuracy, "
        "Hit@k or recall here: those need gold. CIs are percentile cluster-bootstrap 95% "
        "intervals that resample families.",
        "",
        "## Setup",
        "",
        f"- model `{model}` @ `{version}`; condition `{condition.value}`; prompt `{prompt}` "
        f"(sha256 {prompt_sha})",
        f"- gold {gold_version} (test) gates the command; unannotated test letters: {n_letters}",
        f"- expected samples {expected}; present {len(records)}; excluded stale records: {stale}",
    ]
    if t1_unchecked:
        out.append("- T1 inputs unchecked: no letter text was available; the T1 records that "
                   "derive the #d items match on item, version and prompt only")  # fmt: skip
    if condition is not Condition.CLOSED_BOOK:
        out.append(f"- items without a frozen bundle (not scored): {no_bundle}")
    out += ["", "## Schema health", ""]
    out.append(f"- completed records {done}: ok {status['ok']}, format_failure "
               f"{status['format_failure']}, refusal {status['refusal']}")  # fmt: skip
    out.append(
        f"- first-attempt pass: {fmt_metric(first / done if done else None)} ({first}/{done})"
    )
    out.append(
        f"- format-failure rate: {fmt_metric(status['format_failure'] / done if done else None)}"
    )
    out.append(f"- refusal rate: {fmt_metric(status['refusal'] / done if done else None)}")
    out += ["", "## Citation validity", ""]
    out += status_table_lines([row for s in t3 for row in s.rows])
    out.append("")
    out.append(_rate_line("nonexistent-citation rate (verified_invalid / all predicted rows; "
                          "a lower bound)", t3, nonexistent_rate, n_resamples))  # fmt: skip
    out.append(f"- {H1_CAVEAT}")
    if condition is Condition.CLOSED_BOOK:
        out.append(
            "- closed-book fabricated passage ids (non-empty citation_ids; no passages were "
            f"supplied): {sum(s.n_fabricated_refs for s in t3)} references in "
            f"{sum(s.n_fabricated_refs > 0 for s in t3)} samples, "
            f"{sum(s.n_fabricated_ids for s in t3)} ids"
        )
    else:
        n_cited = sum(1 for s in rag if s.n_ids)
        out += ["", "## Retrieval citations", ""]
        out.append(_rate_line(f"in-context id rate (eligible samples {n_cited})", rag,
                              in_context_rate, n_resamples))  # fmt: skip
        out.append(_rate_line(
            f"samples citing an out-of-context id (eligible samples {n_cited}; "
            f"{sum(s.n_out_of_context for s in rag)} out-of-context ids in all)",
            rag, out_of_context_share, n_resamples))  # fmt: skip
    out.append("")
    return "\n".join(out) + "\n"


def run_gold_free(
    *,
    gold_version: str,
    model: str,
    model_version: str | None,
    condition: Condition,
    corpus: str | None,
    t1_prompt: str,
    t23_prompt: str | None,
    trials: int | None,
    gold_dir: Path,
    manifest_dir: Path,
    catalog_dir: Path,
    runs_dir: Path,
    contexts_dir: Path,
    interim_dir: Path,
    tag_exists: Callable[[str], bool],
    export: str = DEFAULT_EXPORT,
    catalogs: Catalogs | None = None,
    n_resamples: int = N_RESAMPLES,
) -> str:
    """Render the gold-free report for ``model`` on the unannotated test letters.

    The letters come from ``resolve_letters`` (``letters: unannotated``), which is the C2 gate:
    frozen gold and its tag. ``condition`` is closed-book or retrieval (the frozen test ``#d``
    bundles, ``contexts_dir``)."""
    if condition is Condition.ORACLE:
        raise ScoreError("ORACLE runs on gold inputs only (C13): there is nothing to score here")
    if condition is Condition.RETRIEVAL and corpus is None:
        raise ScoreError("--condition retrieval needs --corpus")
    if t23_prompt is None:
        t23_prompt = (
            "t2t3_classify_map_closed.v1"
            if condition is Condition.CLOSED_BOOK
            else "t2t3_classify_map_rag.v1"
        )
    base = {
        "name": "gold-free", "split": "test", "gold": gold_version, "tasks": ["T2"],
        "t23_inputs": ["model"], "conditions": [condition.value], "models": [model],
        "trials": 1, "corpus": corpus if condition is Condition.RETRIEVAL else None,
    }  # fmt: skip
    m = RunMatrix.model_validate({**base, "letters": "unannotated"})
    resolved = resolve_letters(
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )  # the C2 gate
    # The sample: every test letter that is not unannotated (the gold letters), plus the planned
    # sample file's letters, which are never gold-free input either.
    test_ids = {str(i) for i in load_split(manifest_dir, export)["letter_ids"]["test"]}
    planned = sample_path(manifest_dir, export)
    planned_ids = (
        {str(i) for i in json.loads(planned.read_text("utf-8"))["letter_ids"]}
        if planned.is_file()
        else set()
    )
    sample = frozenset((test_ids - set(resolved.letter_ids)) | planned_ids)
    letters = [x for x in resolved.letter_ids if x not in planned_ids]
    t1, t23 = load_prompt(t1_prompt), load_prompt(t23_prompt)
    cache = ResponseCache(runs_dir / "cache")
    try:
        version = model_version or discover_model_version(cache, model, t1, letters)
    except NoCachedVersionError as exc:
        raise ScoreError(str(exc)) from exc
    try:  # letter text lets T1 records of an older text read as stale; absent: unchecked
        texts: dict[str, str] | None = load_run_texts(manifest_dir, interim_dir, export, letters)
    except (OSError, ExecuteError):
        texts = None
    t1_recs = t1_trial0_records(cache, m, {model: version}, t1.sha256, texts)[model]
    d_items, _, _ = model_items(letters, t1_recs)
    expected_sha = {i.item_id: fields_sha256(i.fields) for i in d_items}
    params: dict[str, str] | None = None
    bundles: dict[str, ContextBundle] | None = None
    no_bundle = 0
    if condition is Condition.RETRIEVAL:
        loaded = load_contexts(m, manifest_dir=manifest_dir, contexts_root=contexts_dir)
        usable = usable_bundles(loaded, {model: version}, t1.sha256).get((model, condition), {})
        need = bundle_params(loaded, {model: version}, t1.sha256).get((model, condition), {})
        quote_of = {i.item_id: i.fields["deficiency_text"] for i in d_items}
        bundles = {  # a bundle built from another quote than the current one is not usable
            i: b
            for i, b in usable.items()
            if i in quote_of and b.query_sha256 == sha256_text(build_query(quote_of[i]))
        }
        no_bundle = sum(1 for i in expected_sha if i not in bundles)
        expected_sha = {i: str(bundles[i].input_sha256) for i in expected_sha if i in bundles}
        values = {p for i in expected_sha for p in [need.get(i, ())]}
        if len(values) > 1:
            raise ScoreError("the frozen bundles carry different corpus/config/index params")
        params = dict(next(iter(values), ()))
    records, stale = select_current(
        list(cache.iter_records()), inputs=expected_sha,
        trials=None if trials is None else range(trials), model=model, model_version=version,
        task=Task.T2_CLASSIFICATION, condition=condition, prompt_sha256=t23.sha256,
        item_ids=set(expected_sha), params=params,
    )  # fmt: skip
    manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
    info: dict[str, tuple[date | None, str]] = {}
    for line in manifest.read_text("utf-8").splitlines():
        rec = LetterRecord.model_validate_json(line)
        info[rec.letter_id] = (rec.letter_date, rec.family_id)
    t3, rag = gold_free_samples(
        records, letter_info=info, sample_letters=sample,
        catalogs=catalogs or load_catalogs(manifest_dir, catalog_dir), bundles=bundles,
    )  # fmt: skip
    n_trials = len({r.key.trial_id for r in records}) if trials is None else trials
    return render_gold_free(
        model=model, version=version, condition=condition, gold_version=gold_version,
        prompt=t23_prompt, prompt_sha=t23.sha256, n_letters=len(letters), records=records,
        stale=stale, expected=len(expected_sha) * max(n_trials, 1), t3=t3, rag=rag,
        no_bundle=no_bundle, n_resamples=n_resamples, t1_unchecked=texts is None,
    )  # fmt: skip
