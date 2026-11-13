"""Orchestration of ``crl-bench verify devset`` and ``verify threshold`` (kept out of cli.py)."""

from __future__ import annotations

import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from crl_bench.corpus.config import load_retrieval_config
from crl_bench.evaluation.agreement import cohen_kappa, fmt_ci, fmt_metric
from crl_bench.evaluation.retrieval_eval import guard_dev_letters
from crl_bench.evaluation.score import DEV_BANNER
from crl_bench.evaluation.t4 import select_scores
from crl_bench.hashing import sha256_file, sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.pilot import NoCachedVersionError, discover_model_version
from crl_bench.pilot_scored import finalize
from crl_bench.prompts import load_prompt
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval.base import ChunkStore
from crl_bench.runs.contexts import LoadedContexts, load_contexts, usable_bundles
from crl_bench.runs.execute import _t4_inputs, plan_from_cache
from crl_bench.runs.matrix import (
    MatrixError,
    ResolvedLetters,
    load_matrix,
    output_schemas,
    require_default_inputs,
    resolve_letters,
)
from crl_bench.runs.report import records_of, require_ignored_output
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    LetterRecord,
    PlanStatus,
    RemediationOutput,
    RunMatrix,
    RunRecord,
    Task,
    ThresholdLock,
)
from crl_bench.verification.base import (
    load_verifier_config,
    verifier_config_sha256,
    verifier_version,
)
from crl_bench.verification.claims import split_claims
from crl_bench.verification.devset import (
    DEFAULT_SEED,
    FULL_LABEL,
    FULL_N,
    TRIALS,
    Candidate,
    DevsetError,
    DevsetManifest,
    DevsetUnit,
    Scored,
    bacc_ci,
    balanced_accuracy,
    draw,
    draw_overlap,
    fit_tau,
    label_for,
    load_manifest,
    load_salt,
    lock_path,
    manifest_path,
    opaque_ids,
    packet_path,
    read_sheet,
    render_manifest,
    salt_path,
    sensitivity,
    sheet_path,
    source_sha,
    validate_sheet,
    write_frozen,
    write_sheet,
)
from crl_bench.verification.support import ScoreIndex, VerifierCache, premise_of


@dataclass(frozen=True)
class Source:
    m: RunMatrix
    model: str
    resolved: ResolvedLetters
    store: RunStore
    contexts: LoadedContexts
    version: str
    t1_sha: str
    family_of: Mapping[str, str]
    records: list[tuple[str, str, str, RunRecord]]  # (cache_key, condition, item_id, record)
    schemas: Mapping[str, Mapping[Task, str]]  # output_schemas(cfgs): the current T1/T4 schemas
    cfgs: Mapping[str, ModelConfig] | None = None  # current model params; None: not checked


def load_source(
    *,
    matrix: str,
    model: str,
    matrix_path: Path,
    runs_dir: Path,
    manifest_dir: Path,
    gold_dir: Path,
    contexts_dir: Path,
    export: str,
    tag_exists: Callable[[str], bool],
    cfgs: Mapping[str, ModelConfig],
) -> Source:
    """The dev matrix's current T4 RAG records of trials 0 and 1 (stale ones are skipped)."""
    m, _ = load_matrix(matrix_path, matrix)
    if m.split != "dev":
        raise DevsetError("the verifier dev set is drawn from the dev split only")
    if "T4" not in m.tasks:
        raise MatrixError(f"matrix {m.name!r} has no T4 task")
    if model not in m.models:
        raise MatrixError(f"--model {model!r} is not in matrix {m.name!r}: {m.models}")
    m = m.model_copy(update={"models": [model]})
    require_default_inputs(m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export)
    resolved = resolve_letters(
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )
    store = RunStore(runs_dir)
    t1 = load_prompt(m.prompts.T1)
    try:
        version = discover_model_version(store.cache, model, t1, resolved.letter_ids)
    except NoCachedVersionError:
        raise DevsetError(f"no cached runs of {model} for this matrix") from None
    contexts = load_contexts(m, manifest_dir=manifest_dir, contexts_root=contexts_dir)
    plan = plan_from_cache(
        m, resolved.letter_ids, store, {model: version}, contexts, resolved.golds, cfgs=cfgs
    )
    cells = [
        c
        for c in plan.cells
        if c.task is Task.T4_REMEDIATION
        and c.condition.value != "closed_book"
        and c.trial in TRIALS
        and c not in plan.missing
    ]
    recs, _ = records_of(store, cells)
    rows = [
        (r.cache_key, c.condition.value, c.item_id, r)
        for c, r in sorted(recs.items(), key=lambda kv: kv[1].cache_key)
        if r.status == "ok"
    ]
    rows.sort(key=lambda t: t[0])
    manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
    rows_ = [LetterRecord.model_validate_json(x) for x in manifest.read_text("utf-8").splitlines()]
    family_of = {r.letter_id: r.family_id for r in rows_}
    schemas = output_schemas(cfgs)
    return Source(
        m, model, resolved, store, contexts, version, t1.sha256, family_of, rows, schemas, cfgs
    )


def _plan_of(rec: RunRecord) -> RemediationOutput | None:
    if rec.raw_response is None:
        return None
    out = RemediationOutput.model_validate_json(rec.raw_response)
    return None if out.status is PlanStatus.ABSTAIN else out


def candidates_of(src: Source) -> list[Candidate]:
    usable = usable_bundles(src.contexts, {src.model: src.version}, src.t1_sha)
    out: list[Candidate] = []
    for key, cond, item_id, rec in src.records:
        plan = _plan_of(rec)
        bundle = next(
            (
                b[item_id]
                for (mod, c), b in usable.items()
                if mod == src.model and c.value == cond and item_id in b
            ),
            None,
        )
        if plan is None or bundle is None:
            continue
        letter = item_id.split("#", 1)[0]
        context = set(bundle.passage_ids)
        for i, action in enumerate(plan.actions):
            cited = [c for c in dict.fromkeys(action.citation_ids) if c in context]
            if not cited:
                continue
            for j, claim in enumerate(split_claims(action.action)):
                unit = DevsetUnit(
                    unit_id=f"{key}:a{i}:c{j}",
                    item_id=item_id,
                    claim_sha256=sha256_text(claim),
                    cited_in_context=cited,
                    stratum=f"{cond}/{action.basis.value}",
                    letter_id=letter,
                    family_id=src.family_of[letter],
                )
                out.append(Candidate(unit, cond, item_id))
    return out


def _make_salt(annotation_dir: Path, label: str, is_ignored: Callable[[Path], bool] | None) -> str:
    """The id-shuffle salt: made once, git-ignored (fail closed), never overwritten."""
    path = salt_path(annotation_dir, label)
    require_ignored_output(path, is_ignored)
    if path.exists():
        return path.read_text("utf-8").strip()
    salt = secrets.token_hex(16)
    atomic_write_text(path, salt + "\n")
    return salt


def run_sample(
    src: Source,
    *,
    n: int,
    seed: int = DEFAULT_SEED,
    extend_to: int | None = None,
    devset: str | None,
    manifest_dir: Path,
    export: str,
    annotation_dir: Path = Path("annotation"),
    is_ignored: Callable[[Path], bool] | None = None,
) -> tuple[str, DevsetManifest, str]:
    """Draw (or extend) and freeze the manifest. Returns (path name, manifest, status)."""
    cands = candidates_of(src)
    guard_dev_letters(
        {c.unit.letter_id for c in cands}, manifest_dir, export, purpose="verifier dev set"
    )
    cache_keys = [k for k, *_ in src.records]
    label = devset or label_for(extend_to or n)
    if label == FULL_LABEL and (extend_to or n) < FULL_N:
        raise DevsetError(f"the label {FULL_LABEL} needs at least {FULL_N} units (C-6)")
    if extend_to is None:
        path = manifest_path(manifest_dir, label)
        if path.exists():
            raise DevsetError(f"{path.name} exists: a second draw refuses (use --extend-to)")
        salt = _make_salt(annotation_dir, label, is_ignored)
        chosen = draw(cands, n, seed)
        units = [c.unit for c in chosen]
        overlap = draw_overlap([u.unit_id for u in units], seed, str(n))
        man = DevsetManifest(
            label=label, matrix=src.m.name, model=src.model, seed=seed,
            requested_n=max(n, FULL_N), n=len(units), shortfall=max(n, FULL_N) - len(units),
            source_cells_sha256=source_sha(cache_keys), units=units, overlap=overlap,
            salt_sha256=sha256_text(salt),
        )  # fmt: skip
        return path.name, man, write_frozen(path, render_manifest(man), "the dev set")
    path = manifest_path(manifest_dir, label)
    old = load_manifest(path)
    if lock_path(manifest_dir, label).exists():
        raise DevsetError("a threshold lock exists for this dev set: it can no longer be extended")
    for rater in ("R1", "R2"):
        sheet = sheet_path(annotation_dir, label, rater)
        if sheet.exists() and any(lab for lab, _ in read_sheet(sheet).values()):
            raise DevsetError(f"{rater} has typed labels: extending would shift the opaque ids")
    if (old.matrix, old.model, old.seed) != (src.m.name, src.model, seed):
        raise DevsetError("--extend-to needs the same matrix, model and seed as the draw")
    more = draw(cands, extend_to, seed, taken=old.units)
    units = [*old.units, *[c.unit for c in more]]
    new_ids = [c.unit.unit_id for c in more]
    overlap = sorted({*old.overlap, *draw_overlap(new_ids, seed, f"extend{extend_to}")})
    man = DevsetManifest(
        label=old.label, matrix=old.matrix, model=old.model, seed=seed,
        requested_n=max(extend_to, FULL_N), n=len(units),
        shortfall=max(extend_to, FULL_N) - len(units),
        source_cells_sha256=source_sha(cache_keys), units=units, overlap=overlap,
        salt_sha256=old.salt_sha256,
    )  # fmt: skip
    atomic_write_text(path, render_manifest(man))  # appends only: the old units are a prefix
    return path.name, man, "extended"


# --- packet ---------------------------------------------------------------------------------


def _record_of(src: Source, cache_key: str) -> RunRecord:
    path = src.store.cache.root / cache_key[:2] / f"{cache_key}.json"
    try:
        return RunRecord.model_validate_json(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise DevsetError(f"unit source record {cache_key[:12]} is not in the run cache") from exc


def _claim_of(rec: RunRecord, unit_id: str, claim_sha: str) -> tuple[str, str]:
    """(action text, claim text) of a unit; the claim must match the manifest's sha."""
    _, a, c = unit_id.split(":")
    plan = _plan_of(rec)
    if plan is None:
        raise DevsetError(f"unit {unit_id[:20]}: its record holds no plan")
    action = plan.actions[int(a[1:])].action
    claim = split_claims(action)[int(c[1:])]
    if sha256_text(claim) != claim_sha:
        raise DevsetError(f"unit {unit_id[:20]}: the claim no longer matches the manifest")
    return action, claim


def render_packet(
    man: DevsetManifest,
    src: Source,
    chunk_store: ChunkStore,
    rater: str,
    ids: list[str],
    salt: str,
) -> str:
    """Rater packet: quote, action, claim, passages; no model, condition, trial, basis or
    score. Units in a seeded shuffled order."""
    by_id = {u.unit_id: u for u in man.units}
    opaque = opaque_ids(man, rater, salt)  # the rater sees U001..., never the unit id
    wanted = set(ids)
    order = [(o, uid) for o, uid in opaque.items() if uid in wanted]
    inputs = _t4_inputs(
        src.m, src.model, src.version, src.resolved.letter_ids, src.resolved.golds,
        src.store, src.t1_sha, None, src.schemas, src.cfgs,
    )  # fmt: skip
    lines = [f"# Verifier labelling packet, rater {rater}", "", f"{len(order)} units.", ""]
    for shown, uid in order:
        unit = by_id[uid]
        rec = _record_of(src, uid.split(":")[0])
        action, claim = _claim_of(rec, uid, unit.claim_sha256)
        quote = inputs[rec.key.item_id][0]
        lines += [f"## Unit {shown}", "", f"Deficiency: {quote}", "", f"Action: {action}", ""]
        lines += [f"Claim: **{claim}**", "", "Passages:", ""]
        for cid in unit.cited_in_context:
            text = premise_of(chunk_store.texts[chunk_store.position[cid]])
            lines += [f"[{cid}] {text}", ""]
    return "\n".join(lines).rstrip() + "\n"


def run_export(
    src: Source,
    man: DevsetManifest,
    chunk_store: ChunkStore,
    rater: str,
    *,
    annotation_dir: Path,
    is_ignored: Callable[[Path], bool] | None = None,
) -> tuple[Path, Path, int]:
    if rater not in ("R1", "R2"):
        raise DevsetError("--rater must be R1 or R2")
    ids = [u.unit_id for u in man.units] if rater == "R1" else list(man.overlap)
    pkt = packet_path(annotation_dir, man.label, rater)
    require_ignored_output(pkt, is_ignored)  # the packet carries text: fail closed
    salt = load_salt(annotation_dir, man)
    atomic_write_text(pkt, render_packet(man, src, chunk_store, rater, ids, salt))
    sheet = sheet_path(annotation_dir, man.label, rater)
    write_sheet(sheet, list(opaque_ids(man, rater, salt)))  # keyed by opaque ids only
    return pkt, sheet, len(ids)


def run_import(man: DevsetManifest, rater: str, annotation_dir: Path) -> dict[str, int]:
    """Validate a rater's sheet; return label counts."""
    salt = load_salt(annotation_dir, man)
    sheet = read_sheet(sheet_path(annotation_dir, man.label, rater))
    validate_sheet(sheet, list(opaque_ids(man, rater, salt)), f"{rater} sheet")
    counts: dict[str, int] = {}
    for label, _ in sheet.values():
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


# --- threshold -------------------------------------------------------------------------------


def unit_scores(
    man: DevsetManifest, src: Source, chunk_store: ChunkStore, index: ScoreIndex
) -> dict[str, float]:
    """unit id -> claim score (max over its cited in-context passages) from cached scores."""
    out: dict[str, float] = {}
    missing = 0
    for u in man.units:
        rec = _record_of(src, u.unit_id.split(":")[0])
        _, claim = _claim_of(rec, u.unit_id, u.claim_sha256)
        got = [
            index.get(premise_of(chunk_store.texts[chunk_store.position[c]]), claim)
            for c in u.cited_in_context
        ]
        if any(g is None for g in got):
            missing += 1
            continue
        out[u.unit_id] = max(g.score for g in got if g is not None)
    if missing:
        raise DevsetError(f"{missing} unit(s) have no verifier score; run `verify run` first")
    return out


def render_threshold_report(lock: ThresholdLock, scored: list[Scored], kappa_note: str) -> str:
    rows = sensitivity(scored)
    lines = [
        f"# Verifier threshold, dev set {lock.devset}",
        "",
        f"**{DEV_BANNER}**",
        "",
        f"- verifier `{lock.verifier_version}`; config sha256 `{lock.config_sha256}`",
        f"- dev set manifest sha256 `{lock.devset_manifest_sha256}`; labels sha256 "
        f"`{lock.labels_sha256}`",
        f"- units {lock.n_units}: supported {lock.n_supported}, not_supported "
        f"{lock.n_not_supported}, unclear (excluded) {lock.n_unclear}; families {lock.n_families}",
        f"- tau* {lock.tau} (grid step {lock.grid_step}; maximises balanced accuracy, ties: "
        "nearest 0.5, then the lower)",
        f"- balanced accuracy at tau*: {fmt_metric(lock.bacc_at_tau)}; 95% CI "
        f"{_ci(lock.bacc_at_tau_ci, lock.n_families)}",
        f"- balanced accuracy at 0.5: {fmt_metric(lock.bacc_at_0_5)}; 95% CI "
        f"{_ci(lock.bacc_at_0_5_ci, lock.n_families)}",
        f"- R1/R2 agreement on the overlap ({lock.n_overlap} units): {kappa_note}",
        "",
        "## Sensitivity (aggregates only)",
        "",
        "| tau | balanced accuracy | precision | recall | supported share |",
        "|---|---|---|---|---|",
    ]
    for t, b, p, r, sh in rows:
        lines.append(
            f"| {t:.2f} | {fmt_metric(b)} | {fmt_metric(p)} | {fmt_metric(r)} | {fmt_metric(sh)} |"
        )
    return finalize("\n".join(lines) + "\n")


def _ci(ci: tuple[float | None, float | None], n_clusters: int) -> str:
    from crl_bench.evaluation.agreement import BootstrapCI

    lo, hi = ci
    return fmt_ci(BootstrapCI(lo, hi, 0, 1 if lo is not None else 0, n_clusters))


def run_threshold(
    man: DevsetManifest,
    src: Source,
    chunk_store: ChunkStore,
    *,
    verifier_path: Path,
    runs_dir: Path,
    manifest_dir: Path,
    annotation_dir: Path,
    export: str,
    n_resamples: int,
    reports_dir: Path,
) -> tuple[ThresholdLock, Path, Path]:
    guard_dev_letters(
        {u.letter_id for u in man.units}, manifest_dir, export, purpose="verifier dev set"
    )
    salt = load_salt(annotation_dir, man)
    raw1 = read_sheet(sheet_path(annotation_dir, man.label, "R1"))
    map1 = opaque_ids(man, "R1", salt)
    validate_sheet(raw1, list(map1), "R1 sheet")
    sheet1 = {map1[o]: v for o, v in raw1.items()}  # back to unit ids
    cfg, _ = load_verifier_config(verifier_path)
    vversion, vconfig = verifier_version(cfg), verifier_config_sha256(cfg)
    index, _other = select_scores(VerifierCache(runs_dir / "verifier"), vversion, vconfig)
    scores = unit_scores(man, src, chunk_store, index)
    fam = {u.unit_id: u.family_id for u in man.units}
    scored = [
        Scored(uid, fam[uid], scores[uid], lab)  # type: ignore[arg-type]
        for uid, (lab, _) in sorted(sheet1.items())
        if lab in ("supported", "not_supported")
    ]
    n_unclear = sum(lab == "unclear" for lab, _ in sheet1.values())
    tau, bacc = fit_tau(scored, cfg.threshold_grid_step)
    half = balanced_accuracy(scored, 0.5)
    if half is None:
        raise DevsetError("both supported and not_supported labels are needed")
    ci_t = bacc_ci(scored, tau, n_resamples)
    ci_h = bacc_ci(scored, 0.5, n_resamples)
    kappa = None
    note = "no R2 sheet"
    sheet2_path = sheet_path(annotation_dir, man.label, "R2")
    if sheet2_path.exists():
        raw2 = read_sheet(sheet2_path)
        map2 = opaque_ids(man, "R2", salt)
        validate_sheet(raw2, list(map2), "R2 sheet")
        sheet2 = {map2[o]: v for o, v in raw2.items()}
        k = cohen_kappa([(sheet1[u][0], sheet2[u][0]) for u in man.overlap])
        kappa = k.kappa
        note = f"kappa {fmt_metric(k.kappa)}, observed agreement {fmt_metric(k.raw_agreement)}"
        if k.kappa is None:
            note += f" (undefined: {k.reason})"
    lock = ThresholdLock(
        devset=man.label, tau=tau, grid_step=cfg.threshold_grid_step,
        verifier_version=vversion, config_sha256=vconfig,
        devset_manifest_sha256=sha256_file(manifest_path(manifest_dir, man.label)),
        labels_sha256=sha256_file(sheet_path(annotation_dir, man.label, "R1")),
        labels_r2_sha256=sha256_file(sheet2_path) if sheet2_path.exists() else None,
        n_units=len(sheet1), n_supported=sum(s.label == "supported" for s in scored),
        n_not_supported=sum(s.label == "not_supported" for s in scored), n_unclear=n_unclear,
        bacc_at_tau=bacc, bacc_at_tau_ci=(ci_t.lo, ci_t.hi), bacc_at_0_5=half,
        bacc_at_0_5_ci=(ci_h.lo, ci_h.hi), n_families=ci_t.n_clusters, kappa_r1_r2=kappa,
        n_overlap=len(man.overlap),
    )  # fmt: skip
    path = lock_path(manifest_dir, man.label)
    write_frozen(path, lock.model_dump_json(indent=2) + "\n", "the threshold lock")
    report = reports_dir / f"verifier-threshold-{man.label}.md"
    atomic_write_text(report, render_threshold_report(lock, scored, note))
    return lock, path, report


def load_chunk_store_for(
    src: Source, corpus_dir: Path, manifest_dir: Path, retrieval_config: Path
) -> ChunkStore:
    rcfg, _ = load_retrieval_config(retrieval_config)
    return ChunkStore.load(corpus_dir, manifest_dir, str(src.m.corpus), rcfg.pit)
