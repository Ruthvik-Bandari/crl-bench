"""Orchestration of ``crl-bench audit`` (kept out of cli.py). Test split: every entry point
passes the C2 gate and the release threshold lock (D-007: the lock comes before the audit)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from crl_bench.annotation.split import load_split
from crl_bench.evaluation import audit as au
from crl_bench.evaluation.agreement import cluster_bootstrap, cohen_kappa, fmt_ci, fmt_metric
from crl_bench.evaluation.t4 import TAUS, _supported, load_lock, require_release_lock
from crl_bench.hashing import sha256_file, sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.pilot import NoCachedVersionError, discover_model_version
from crl_bench.pilot_scored import finalize
from crl_bench.prompts import load_prompt
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval.base import ChunkStore
from crl_bench.runs.contexts import LoadedContexts, load_contexts, usable_bundles
from crl_bench.runs.execute import plan_from_cache
from crl_bench.runs.matrix import (
    MatrixError,
    ResolvedLetters,
    load_matrix,
    require_default_inputs,
    resolve_letters,
)
from crl_bench.runs.report import records_of, require_ignored_output
from crl_bench.runs.runner import gold_t4_inputs
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    Condition,
    LetterRecord,
    PlanStatus,
    RemediationOutput,
    RunMatrix,
    RunRecord,
    Task,
    ThresholdLock,
)
from crl_bench.verification.devset import write_frozen
from crl_bench.verification.support import (
    ScoreIndex,
    VerifierCache,
    lookup_plan,
    premise_of,
    read_index,
)


@dataclass(frozen=True)
class AuditSource:
    m: RunMatrix
    resolved: ResolvedLetters
    store: RunStore
    contexts: LoadedContexts
    versions: Mapping[str, str]
    t1_sha: str
    family_of: Mapping[str, str]
    lock: ThresholdLock
    lock_sha256: str
    rows: list[tuple[str, str, str, str, RunRecord]]  # cache_key, model, condition, item, record


def _plan_of(rec: RunRecord) -> RemediationOutput | None:
    if rec.raw_response is None:
        return None
    out = RemediationOutput.model_validate_json(rec.raw_response)
    return None if out.status is PlanStatus.ABSTAIN else out


def load_audit_source(
    *,
    matrix: str,
    lock: Path,
    matrix_path: Path,
    runs_dir: Path,
    manifest_dir: Path,
    gold_dir: Path,
    contexts_dir: Path,
    export: str,
    tag_exists: Callable[[str], bool],
    cfgs: Mapping[str, ModelConfig],
    annotation_dir: Path = Path("annotation"),
) -> AuditSource:
    """The test matrix's current ``#g`` RETRIEVAL/ORACLE records of trial 0 (ok, not abstained)."""
    m, _ = load_matrix(matrix_path, matrix)
    if m.split != "test":
        raise au.AuditError("the audit is drawn from the test split's gold sample")
    if "T4" not in m.tasks:
        raise MatrixError(f"matrix {m.name!r} has no T4 task")
    require_default_inputs(m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export)
    resolved = resolve_letters(  # the C2 gate, before anything else is read
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )
    release = require_release_lock(load_lock(lock), manifest_dir, annotation_dir)
    dev = {str(i) for i in load_split(manifest_dir, export)["letter_ids"]["dev"]}
    if dev & set(resolved.letter_ids):
        raise au.AuditError("an audit letter is in the dev split")
    store = RunStore(runs_dir)
    t1 = load_prompt(m.prompts.T1)
    versions: dict[str, str] = {}
    for model in m.models:
        try:
            versions[model] = discover_model_version(store.cache, model, t1, resolved.letter_ids)
        except NoCachedVersionError:
            versions[model] = "unknown"
    contexts = load_contexts(m, manifest_dir=manifest_dir, contexts_root=contexts_dir)
    plan = plan_from_cache(
        m, resolved.letter_ids, store, versions, contexts, resolved.golds, cfgs=cfgs
    )
    cells = [
        c
        for c in plan.cells
        if c.task is Task.T4_REMEDIATION
        and c.condition is not Condition.CLOSED_BOOK
        and c.inputs == "g"
        and c.trial == 0
        and c not in plan.missing
    ]
    recs, _ = records_of(store, cells)
    rows = [
        (r.cache_key, c.model, c.condition.value, c.item_id, r)
        for c, r in recs.items()
        if r.status == "ok" and _plan_of(r) is not None
    ]
    rows.sort(key=lambda t: t[0])
    manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
    letters = [
        LetterRecord.model_validate_json(x) for x in manifest.read_text("utf-8").splitlines()
    ]
    family_of = {r.letter_id: r.family_id for r in letters}
    return AuditSource(
        m, resolved, store, contexts, versions, t1.sha256, family_of, release,
        sha256_file(lock), rows,
    )  # fmt: skip


def candidates_of(src: AuditSource) -> list[au.AuditCandidate]:
    out = []
    for key, model, cond, item_id, rec in src.rows:
        plan = _plan_of(rec)
        if plan is None:
            continue
        letter = item_id.split("#", 1)[0]
        out.append(
            au.AuditCandidate(
                key, model, cond, item_id, letter, src.family_of[letter], len(plan.actions)
            )
        )
    return out


def run_sample(
    src: AuditSource,
    *,
    n: int,
    double: int,
    seed: int,
    manifest_dir: Path,
    annotation_dir: Path,
    is_ignored: Callable[[Path], bool] | None = None,
) -> au.AuditManifest:
    """Draw and freeze the audit: the key (git-ignored) first, then the committed manifest."""
    mpath, kpath = au.manifest_path(manifest_dir), au.key_path(annotation_dir)
    if mpath.exists() or kpath.exists():
        raise au.AuditError("an audit draw exists: a second draw refuses (it is frozen)")
    require_ignored_output(kpath, is_ignored)  # the key links ids to conditions: fail closed
    ids, dbl = au.draw_audit(candidates_of(src), n, double, seed)
    key = au.AuditKey(
        entries={
            a: au.KeyEntry(
                cache_key=c.cache_key, model=c.model, condition=c.condition, item_id=c.item_id,
                letter_id=c.letter_id, family_id=c.family_id, n_actions=c.n_actions,
            )
            for a, c in ids.items()
        }
    )  # fmt: skip
    key_text = key.model_dump_json(indent=2) + "\n"
    counts: dict[str, int] = defaultdict(int)
    for c in ids.values():
        counts[c.stratum] += 1
    man = au.AuditManifest(
        version=au.VERSION, matrix=src.m.name, seed=seed, n=len(ids), n_double=len(dbl),
        strata_counts=dict(sorted(counts.items())), audit_ids=sorted(ids), double=dbl,
        key_sha256=sha256_text(key_text), lock_sha256=src.lock_sha256,
        source_cells_sha256=au.source_sha([k for k, *_ in src.rows]),
        display_order="seeded permutation per plan: Random(f'{seed}:display:{audit_id}').shuffle",
    )  # fmt: skip
    write_frozen(kpath, key_text, "the audit key")
    write_frozen(mpath, man.model_dump_json(indent=2) + "\n", "the audit manifest")
    return man


# --- packet and sheets -----------------------------------------------------------------------


def _record(src: AuditSource, cache_key: str) -> RunRecord:
    path = src.store.cache.root / cache_key[:2] / f"{cache_key}.json"
    try:
        return RunRecord.model_validate_json(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise au.AuditError(f"audit record {cache_key[:12]} is not in the run cache") from exc


def require_same_lock(man: au.AuditManifest, lock: Path) -> None:
    """Export, import and report run against the lock the audit was drawn under: another lock
    would change the validation tau silently (X1, D-007)."""
    if sha256_file(lock) != man.lock_sha256:
        raise au.AuditError("the threshold lock differs from the one the audit was drawn under")


def require_c2(
    man: au.AuditManifest,
    matrix_path: Path,
    manifest_dir: Path,
    gold_dir: Path,
    export: str,
    tag_exists: Callable[[str], bool],
) -> None:
    """The C2 gate for the audit commands that read no run data (``audit import``): frozen
    gold, its tag and default inputs, exactly as ``sample`` and ``export`` require."""
    m, _ = load_matrix(matrix_path, man.matrix)
    require_default_inputs(m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export)
    resolve_letters(
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )


def _ids_for(man: au.AuditManifest, rater: str) -> list[str]:
    if rater not in ("R1", "R2"):
        raise au.AuditError("--rater must be R1 or R2")
    return sorted(man.audit_ids) if rater == "R1" else sorted(man.double)


def render_packet(
    man: au.AuditManifest,
    key: au.AuditKey,
    src: AuditSource,
    chunk_store: ChunkStore,
    ids: list[str],
) -> str:
    """Per plan: quote, gold requests, the passages (display permutation) and the actions. No
    model, condition, trial, stratum or verifier flag anywhere."""
    inputs = gold_t4_inputs(src.resolved.golds)
    lines = [
        "# Audit packet",
        "",
        f"{len(ids)} plans. A packet may hold several plans for the same deficiency; rate each "
        "plan on its own, without comparing it to the others.",
        "",
    ]
    for aid in au.packet_order(ids, key, man.seed):
        e = key.entries[aid]
        rec = _record(src, e.cache_key)
        out = _plan_of(rec)
        if out is None:
            raise au.AuditError(f"{aid}: its record holds no plan")
        quote, requests = inputs[e.item_id]
        bundle = usable_bundles(src.contexts, src.versions, src.t1_sha)[
            (e.model, Condition(e.condition))
        ][e.item_id]
        lines += [f"## {aid}", "", f"Deficiency: {quote}", "", "FDA requests:"]
        lines += [f"[{i}] {r}" for i, r in enumerate(requests)] or ["(none stated)"]
        lines += ["", "Passages:", ""]
        for cid in au.display_permutation(bundle.passage_ids, man.seed, aid):
            lines += [f"[{cid}] {premise_of(chunk_store.texts[chunk_store.position[cid]])}", ""]
        lines += [f"Plan status: {out.status.value}", "", "Actions:", ""]
        for i, a in enumerate(out.actions):
            cites = ", ".join(a.citation_ids) or "none"
            reqs = ", ".join(map(str, a.addresses_requests)) or "none"
            lines += [
                f"{i}. {a.action}",
                f"   basis: {a.basis.value}; cites: {cites}; addresses requests: {reqs}",
            ]
        lines += ["", "Assumptions: " + ("; ".join(out.assumptions) or "none")]
        lines += ["Missing information: " + ("; ".join(out.missing_information) or "none"), ""]
    return "\n".join(lines).rstrip() + "\n"


def run_export(
    man: au.AuditManifest,
    key: au.AuditKey,
    src: AuditSource,
    chunk_store: ChunkStore,
    rater: str,
    *,
    annotation_dir: Path,
    is_ignored: Callable[[Path], bool] | None = None,
) -> tuple[Path, int]:
    ids = _ids_for(man, rater)
    pkt = au.packet_path(annotation_dir, rater)
    require_ignored_output(pkt, is_ignored)
    atomic_write_text(pkt, render_packet(man, key, src, chunk_store, ids))
    au.write_sheet(au.plans_sheet(annotation_dir, rater), au.PLAN_COLUMNS, [(a,) for a in ids], 1)
    action_keys = [(a, str(i)) for a in ids for i in range(key.entries[a].n_actions)]
    au.write_sheet(au.actions_sheet(annotation_dir, rater), au.ACTION_COLUMNS, action_keys, 2)
    return pkt, len(ids)


def _expected_actions(key: au.AuditKey, ids: list[str]) -> list[tuple[str, int]]:
    return [(a, i) for a in ids for i in range(key.entries[a].n_actions)]


def run_import(
    man: au.AuditManifest, key: au.AuditKey, rater: str, annotation_dir: Path
) -> dict[str, int]:
    ids = _ids_for(man, rater)
    plans = au.read_sheet(au.plans_sheet(annotation_dir, rater), au.PLAN_COLUMNS)
    acts = au.read_sheet(au.actions_sheet(annotation_dir, rater), au.ACTION_COLUMNS)
    au.validate_plans(plans, ids, f"{rater} plan sheet")
    au.validate_actions(acts, _expected_actions(key, ids), f"{rater} action sheet")
    return {"plans": len(plans), "actions": len(acts)}


# --- report ----------------------------------------------------------------------------------


def _share(rows: list[tuple[str, bool]]) -> float | None:
    return None if not rows else sum(v for _, v in rows) / len(rows)


def _boot(rows: list[tuple[str, bool]], n: int) -> str:
    clusters: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for fam, v in rows:
        clusters[fam].append((fam, v))
    return fmt_ci(cluster_bootstrap(clusters, _share, n_resamples=n))


def _kappa_line(name: str, pairs: list[tuple[str, str]]) -> str:
    k = cohen_kappa(pairs)
    return (
        f"- {name}: kappa {fmt_metric(k.kappa)}, agreement {fmt_metric(k.raw_agreement)}, n {k.n}"
    )


def _entry_stratum(e: au.KeyEntry) -> str:
    return f"{e.model}/{e.condition}"


def render_report(
    man: au.AuditManifest,
    key: au.AuditKey,
    plans: dict[str, dict[str, dict[str, str]]],
    acts: dict[str, dict[tuple[str, int], dict[str, str]]],
    validation: list[tuple[float, int, float | None, float | None]] | None,
    lock: ThresholdLock,
    n_unscored: int,
    n_resamples: int,
) -> str:
    """Aggregates only. ``plans[rater][audit_id]``, ``acts[rater][(audit_id, idx)]``;
    ``validation`` rows are (tau, actions compared, balanced accuracy, kappa)."""
    r1p, r1a = plans["R1"], acts["R1"]
    strata = sorted({_entry_stratum(e) for e in key.entries.values()})
    out = [
        f"# Audit report {man.version}",
        "",
        "**Human audit (proposal section 5.3): descriptive, not a test of H1-H4**",
        "",
        f"- {man.n} plans, {man.n_double} double-rated; seed {man.seed}; threshold lock sha256 "
        f"`{man.lock_sha256}`; key sha256 `{man.key_sha256}`",
        "- Strata (model/condition) are named only here, after unblinding through the key.",
        "",
        "## Plan questions per stratum (rater 1; share with family cluster-bootstrap 95% CI)",
        "",
    ]
    for q in au.PLAN_QUESTIONS:
        out += [f"### {q}", ""]
        for s in [*strata, "all"]:
            aids = [a for a, e in key.entries.items() if s == "all" or _entry_stratum(e) == s]
            for lab in ("yes", "partly"):
                rows = [(key.entries[a].family_id, r1p[a][q] == lab) for a in aids]
                out.append(
                    f"- {s}: {lab} {fmt_metric(_share(rows))} of {len(rows)}; "
                    f"CI {_boot(rows, n_resamples)}"
                )
        out.append("")
    out += ["## Action flags per stratum (rater 1)", ""]
    for f in au.ACTION_FLAGS:
        out += [f"### {f}", ""]
        for s in [*strata, "all"]:
            frows = [
                (key.entries[a].family_id, r1a[(a, i)][f] == "true")
                for (a, i) in sorted(r1a)
                if s == "all" or _entry_stratum(key.entries[a]) == s
            ]
            out.append(
                f"- {s}: {fmt_metric(_share(frows))} of {len(frows)} actions; "
                f"CI {_boot(frows, n_resamples)}"
            )
        out.append("")
    out += ["## Rater agreement on the double-rated plans (Cohen's kappa)", ""]
    if "R2" not in plans:
        out += ["- no rater-2 sheets", ""]
    else:
        r2p, r2a = plans["R2"], acts["R2"]
        for q in au.PLAN_QUESTIONS:
            out.append(_kappa_line(q, [(r1p[a][q], r2p[a][q]) for a in man.double]))
        for f in au.ACTION_FLAGS:
            out.append(_kappa_line(f, [(r1a[x][f], r2a[x][f]) for x in sorted(r2a)]))
        out.append("")
    out += [
        "## Verifier validation (rater 1's unsupported_claim flags vs the verifier's flag)",
        "",
        "Validation only: the threshold is never changed by the audit (X1, D-007).",
        "",
    ]
    if validation is None:
        out += ["- NOT EVALUATED (no verifier scores or corpus text here)", ""]
    else:
        out += [
            f"- against R1 flags; locked tau {lock.tau}; plans without complete verifier "
            f"scores {n_unscored}",
            "",
            "| tau | actions | balanced accuracy | kappa |",
            "|---|---|---|---|",
        ]
        for tau, n_pairs, b, k in validation:
            mark = " (locked)" if tau == lock.tau else ""
            out.append(f"| {tau}{mark} | {n_pairs} | {fmt_metric(b)} | {fmt_metric(k)} |")
        out.append("")
    return finalize("\n".join(out) + "\n")


def run_report(
    man: au.AuditManifest,
    key: au.AuditKey,
    src: AuditSource,
    chunk_store: ChunkStore | None,
    *,
    annotation_dir: Path,
    runs_dir: Path,
    n_resamples: int,
    out_path: Path,
    is_ignored: Callable[[Path], bool] | None = None,
) -> Path:
    require_ignored_output(out_path, is_ignored)
    plans: dict[str, dict[str, dict[str, str]]] = {}
    acts: dict[str, dict[tuple[str, int], dict[str, str]]] = {}
    for rater in ("R1", "R2"):
        if rater == "R2" and not au.plans_sheet(annotation_dir, "R2").exists():
            continue
        run_import(man, key, rater, annotation_dir)  # complete and valid, or refuse
        rows = au.read_sheet(au.plans_sheet(annotation_dir, rater), au.PLAN_COLUMNS)
        plans[rater] = {r["audit_id"]: r for r in rows}
        arows = au.read_sheet(au.actions_sheet(annotation_dir, rater), au.ACTION_COLUMNS)
        acts[rater] = {(r["audit_id"], int(r["action_idx"])): r for r in arows}
    index: ScoreIndex = read_index(
        VerifierCache(runs_dir / "verifier"), src.lock.verifier_version, src.lock.config_sha256
    )
    validation: list[tuple[float, int, float | None, float | None]] | None = None
    unscored = 0
    if len(index) and chunk_store is not None:
        text_of = _text_of(chunk_store)
        usable = usable_bundles(src.contexts, src.versions, src.t1_sha)
        supports = []
        for aid, e in sorted(key.entries.items()):
            plan = _plan_of(_record(src, e.cache_key))
            if plan is None:
                raise au.AuditError(f"{aid}: its record holds no plan")
            bundle = usable[(e.model, Condition(e.condition))][e.item_id]
            sup = lookup_plan(plan, bundle.passage_ids, text_of, index)
            if sup is None:
                unscored += 1
            else:
                supports.append((aid, sup))
        validation = []
        for tau in sorted({*TAUS, src.lock.tau}):
            pairs = [
                (acts["R1"][(aid, i)]["unsupported_claim"] == "true", not _supported(sup, i, tau))
                for aid, sup in supports
                for i in range(len(sup.actions))
            ]
            b, k = au.bacc_and_kappa(pairs)
            validation.append((tau, len(pairs), b, k))
    text = render_report(man, key, plans, acts, validation, src.lock, unscored, n_resamples)
    atomic_write_text(out_path, text)
    return out_path


def _text_of(chunk_store: ChunkStore) -> Callable[[str], str]:
    def text_of(chunk_id: str) -> str:
        return chunk_store.texts[chunk_store.position[chunk_id]]

    return text_of
