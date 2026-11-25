"""Command-line entry point: ``crl-bench``."""

from __future__ import annotations

import csv
import io
import json
import shutil
import time
from collections import Counter
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, NoReturn, cast

import typer

from crl_bench import __version__
from crl_bench.annotation.assist import (
    AssistError,
    load_suggestions,
    load_tasks,
)
from crl_bench.annotation.assist import merge as assist_merge
from crl_bench.annotation.assist_stats import compute_stats
from crl_bench.annotation.assist_stats import render as render_stats
from crl_bench.annotation.freeze import (
    FreezeError,
    GoldError,
    freeze,
    freeze_silver,
    load_gold,
)
from crl_bench.annotation.importer import AnnotationImportError, import_export, letter_ids_in
from crl_bench.annotation.sample import sample_path, split_letter_ids, write_sample
from crl_bench.annotation.silver import (
    CHECK_N,
    CHECK_SEED,
    SilverAlias,
    SilverError,
    build_silver,
    load_check,
    subset_tasks,
    write_check,
)
from crl_bench.annotation.silver_check import check_aliases, check_report
from crl_bench.annotation.silver_review import report_from_file
from crl_bench.annotation.split import SPLIT_DEFAULT_SEED, SplitError, split_path, write_split
from crl_bench.annotation.tasks import (
    DEFAULT_OUT,
    TaskExportError,
    export_tasks,
    load_canonical,
    load_guidance_titles,
    load_silver_refs,
)
from crl_bench.catalogs.cfr import build_cfr_catalog
from crl_bench.catalogs.citations import ich_codes_in, included_letters
from crl_bench.catalogs.ecfr import EcfrClient, EcfrError
from crl_bench.catalogs.fda_guidance import ingest_fda_guidance
from crl_bench.catalogs.ich import SEED_PATH, IchCatalogError, build_ich_catalog
from crl_bench.codebook import CodebookError, check_codebook
from crl_bench.corpus.build import (
    CorpusBuildError,
    build_corpus,
    chunking_sha256,
    distribution,
    load_sources,
    verify_corpus,
)
from crl_bench.corpus.config import RetrievalConfigError, load_retrieval_config
from crl_bench.corpus.fetch import (
    CorpusSelectionError,
    fetch_corpus,
    gold_guidance_targets,
    load_references,
    select_documents,
    source_file,
)
from crl_bench.corpus.ich_dates import IchDatesError, load_ich_chains, load_ich_dates
from crl_bench.corpus.ids import guidance_doc_id, ich_doc_id
from crl_bench.corpus.ocr import (
    OcrInputError,
    PinnedTesseract,
    load_ocr,
    refresh_ocr,
    update_fingerprint,
)
from crl_bench.corpus.text import TextExtractionError, document_text, ocr_page_texts
from crl_bench.demo import DEFAULT_MATRICES, DemoError, DemoSettings, assemble
from crl_bench.demo_render import render_html, render_markdown
from crl_bench.evaluation.agreement import (
    M1_THRESHOLD,
    M2_THRESHOLD,
    N_RESAMPLES,
    AgreementError,
    compute_agreement,
    file_sha256,
    kappa_summary,
    milestone,
    render_agreement_report,
    render_disagreements,
)
from crl_bench.evaluation.audit import DEFAULT_DOUBLE as AUDIT_DOUBLE
from crl_bench.evaluation.audit import DEFAULT_N as AUDIT_N
from crl_bench.evaluation.audit import DEFAULT_SEED as AUDIT_SEED
from crl_bench.evaluation.audit import AuditError
from crl_bench.evaluation.audit import AuditKey as AuditKeyT
from crl_bench.evaluation.audit import AuditManifest as AuditManifestT
from crl_bench.evaluation.audit import key_path as audit_key_path
from crl_bench.evaluation.audit import load_key as load_audit_key
from crl_bench.evaluation.audit import load_manifest as load_audit_manifest
from crl_bench.evaluation.audit import manifest_path as audit_manifest_path
from crl_bench.evaluation.audit_run import AuditSource as AuditSourceT
from crl_bench.evaluation.audit_run import (
    load_audit_source,
)
from crl_bench.evaluation.audit_run import require_c2 as require_audit_c2
from crl_bench.evaluation.audit_run import (
    require_same_lock as require_same_audit_lock,
)
from crl_bench.evaluation.audit_run import run_export as run_audit_export
from crl_bench.evaluation.audit_run import run_import as run_audit_import
from crl_bench.evaluation.audit_run import run_report as run_audit_report
from crl_bench.evaluation.audit_run import run_sample as run_audit_sample
from crl_bench.evaluation.baselines import run_baselines
from crl_bench.evaluation.gold_free import run_gold_free
from crl_bench.evaluation.pilot import write_gold_template
from crl_bench.evaluation.retrieval_eval import (
    DEFAULT_EXPORT,
    PitExclusions,
    RetrievalEvalError,
    build_retrievers,
    eval_queries,
    gold_source_label,
    guard_dev_letters,
    load_dev_gold,
    load_letter_meta,
    not_evaluated_line,
    pilot_letters,
    render_report,
    report_context,
    run_evaluation,
    silver_queries,
)
from crl_bench.evaluation.score import ScoreError, run_score
from crl_bench.evaluation.t4 import run_score_remediation, write_t4_report
from crl_bench.extract.letters import MixedOcrEngineError, extract_letters
from crl_bench.extract.pages import (
    OcrUnavailableError,
    PdfExtractionError,
    TesseractEngine,
    extract_all,
)
from crl_bench.hashing import sha256_file
from crl_bench.ingest.download import DownloadError, https_open
from crl_bench.ingest.openfda import ingest_snapshot
from crl_bench.ingest.pdfs import ingest_pdfs, load_pdf_records
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.io import atomic_write_text, write_jsonl
from crl_bench.pilot import (
    DEFAULT_SEED,
    T1_PROMPT,
    OfflineIncompleteError,
    SelectionError,
    build_scored,
    discover_model_version,
    expected_pilot_runs,
    gold_letters,
    load_candidates,
    load_letter_texts,
    load_selection,
    reference_rows,
    report_name,
    run_pilot,
    run_pilot_offline,
    select_letters,
    selection_payload,
    write_report,
    write_selection,
)
from crl_bench.pilot_refs import (
    AuditMergeError,
    audit_name,
    load_cfr_headings,
    write_reference_audit,
)
from crl_bench.pilot_scored import (
    FIXTURE_DIR,
    FixtureError,
    finalize,
    fixture_name,
    load_fixture,
    render_scored,
    write_fixture,
)
from crl_bench.prompts import PromptError, load_prompt
from crl_bench.providers.base import ProviderError
from crl_bench.providers.config import DEFAULT_MODELS_PATH, load_models
from crl_bench.providers.guard import check_billing
from crl_bench.providers.openai_compatible import OpenAICompatibleProvider
from crl_bench.references.inventory import build_inventory
from crl_bench.references.resolve import CatalogsMissingError, load_catalogs, resolve_text
from crl_bench.retrieval.base import ChunkStore, RetrievalError
from crl_bench.retrieval.dense import (
    PROBE_QUERIES,
    DenseUnavailableError,
    SentenceTransformerEncoder,
    WeightsError,
    build_dense_index,
    check_sample,
    index_dir,
    index_meta_path,
    load_dense_index,
)
from crl_bench.runs.cache import CacheError
from crl_bench.runs.cli_support import run_matrix
from crl_bench.runs.contexts import (
    ContextsError,
    generate_contexts,
    git_ignored,
)
from crl_bench.runs.execute import (
    ExecuteError,
)
from crl_bench.runs.matrix import (
    MatrixError,
    TestGateError,
    git_tag_exists,
    load_matrix,
    matrix_from_items,
    output_schemas,
    require_default_inputs,
    require_default_split_inputs,
)
from crl_bench.runs.missing import missing_runs
from crl_bench.runs.report import UnignoredOutputError, require_ignored_output
from crl_bench.runs.runner import TrialConfigError
from crl_bench.runs.store import RunStore
from crl_bench.schema_export import stale_schemas, write_schemas
from crl_bench.schemas import Condition, GoldLetter, LetterRecord, RunMatrix, VerifierConfig
from crl_bench.verification.base import Verifier, VerifierConfigError
from crl_bench.verification.cli_support import pin_lines, run_verify
from crl_bench.verification.devset import DEFAULT_SEED as DEVSET_SEED
from crl_bench.verification.devset import DevsetError
from crl_bench.verification.devset import load_manifest as load_devset_manifest
from crl_bench.verification.devset import manifest_path as devset_manifest_path
from crl_bench.verification.devset_run import Source as DevsetSource
from crl_bench.verification.devset_run import load_chunk_store_for as load_devset_chunk_store
from crl_bench.verification.devset_run import load_source as load_devset_source
from crl_bench.verification.devset_run import run_export as run_devset_export
from crl_bench.verification.devset_run import run_import as run_devset_import
from crl_bench.verification.devset_run import run_sample as run_devset_sample
from crl_bench.verification.devset_run import run_threshold as run_devset_threshold

app = typer.Typer(no_args_is_help=True, add_completion=False)
schemas_app = typer.Typer(no_args_is_help=True, help="LLM output JSON schemas.")
ingest_app = typer.Typer(no_args_is_help=True, help="Download and record source data.")
app.add_typer(schemas_app, name="schemas")
extract_app = typer.Typer(no_args_is_help=True, help="Extract text from stored sources.")
app.add_typer(ingest_app, name="ingest")
app.add_typer(extract_app, name="extract")
catalog_app = typer.Typer(no_args_is_help=True, help="Snapshot official regulatory catalogs.")
app.add_typer(catalog_app, name="catalog")
references_app = typer.Typer(no_args_is_help=True, help="Find and resolve citations in letters.")
app.add_typer(references_app, name="references")
corpus_app = typer.Typer(no_args_is_help=True, help="Build the retrieval corpus.")
app.add_typer(corpus_app, name="corpus")
retrieval_app = typer.Typer(no_args_is_help=True, help="Retrieval indexes and evaluation.")
app.add_typer(retrieval_app, name="retrieval")

pilot_app = typer.Typer(
    invoke_without_command=True,
    help="Week-1 pilot: T1 + closed-book T2+T3 on 10 letters. `pilot export-template` writes "
    "the hand-segmentation CSV.",
)
app.add_typer(pilot_app, name="pilot")

SchemaDir = Annotated[Path, typer.Option(help="Directory holding the committed schemas.")]
RawDir = Annotated[Path, typer.Option(help="Where raw downloads go (never committed).")]
ManifestDir = Annotated[Path, typer.Option(help="Where committed manifests go.")]
CatalogDir = Annotated[
    Path, typer.Option(help="Committed catalog inputs (the eCFR history lives here).")
]


_PRODUCERS = (  # path fragment -> the command that produces that input
    ("extracted.jsonl", "`crl-bench extract letters` (after `ingest pdfs` and `extract pages`)"),
    ("data/interim", "`crl-bench extract letters` (after `ingest pdfs` and `extract pages`)"),
    ("openfda-crl-pdfs", "`crl-bench ingest pdfs`"),
    ("openfda-crl-", "`crl-bench ingest openfda`"),
    ("extraction-", "`crl-bench extract letters`"),
    ("pilot-selection-", "`crl-bench pilot`"),
    ("catalog-fda-guidance", "`crl-bench catalog fda-guidance`"),
    ("catalog-ich", "`crl-bench catalog ich`"),
    ("catalog-cfr", "`crl-bench catalog cfr`"),
    ("ecfr", "`crl-bench catalog cfr`"),
    ("data/gold", "`crl-bench gold freeze` (frozen gold; see annotation/README.md)"),
    ("gold-v", "`crl-bench gold freeze` (frozen gold; see annotation/README.md)"),
    ("prompts/", "COMMITTED"),
)


def _fail(exc: Exception, command: str) -> NoReturn:
    """One-line error, no traceback; a missing file names the command that produces it."""
    if isinstance(exc, FileNotFoundError) and exc.filename is not None:
        path = str(exc.filename)
        maker = next((cmd for frag, cmd in _PRODUCERS if frag in path), "the command that makes it")
        if maker == "COMMITTED":
            name = Path(path).stem
            message = (
                f"{command}: unknown prompt {name!r}: no prompts/{name}.md (check the name; "
                "committed prompts are restored with git)"
            )
        else:
            message = f"{command}: missing input {path}; produce it with {maker}"
    else:
        message = f"{command}: {exc}"
    typer.echo(" ".join(message.split()), err=True)
    raise typer.Exit(code=1) from exc


def _write_out(out: Path, report: str, command: str, *, test: bool) -> None:
    """Write a report; a test-split output must be git-ignored first (C1, fail closed)."""
    try:
        if test:
            require_ignored_output(out, git_ignored)
    except _CLI_ERRORS as exc:
        _fail(exc, command)
    atomic_write_text(out, report)
    typer.echo(f"wrote {out}")


# What a PR 7 command can raise on bad input or a refused gate: one line, exit 1.
_CLI_ERRORS: tuple[type[Exception], ...] = (
    ScoreError, TestGateError, ContextsError, MatrixError, RetrievalEvalError,
    RetrievalConfigError, RetrievalError, CorpusBuildError, GoldError, SplitError, TaskExportError,
    CacheError, CatalogsMissingError, PromptError, ProviderError, OfflineIncompleteError,
    ExecuteError, TrialConfigError, UnignoredOutputError, FileNotFoundError,
)  # fmt: skip


@ingest_app.command("openfda")
def ingest_openfda(
    raw_dir: RawDir = Path("data/raw"), manifest_dir: ManifestDir = Path("data/manifests")
) -> None:
    """Snapshot the current openFDA Complete Response Letter export."""
    meta = ingest_snapshot(raw_dir, manifest_dir)
    excluded = meta.record_count - meta.included_count
    typer.echo(
        f"openFDA CRL export {meta.export_date}: {meta.record_count} records, "
        f"{meta.included_count} included, {excluded} excluded (sha256 {meta.archive_sha256[:12]})"
    )


@ingest_app.command("pdfs")
def ingest_pdfs_command(
    raw_dir: RawDir = Path("data/raw"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    letters_export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = (
        "2026-10-05"
    ),
) -> None:
    """Snapshot openFDA's two CRL PDF archives and map PDFs to letters."""
    result = ingest_pdfs(raw_dir, manifest_dir, date.fromisoformat(letters_export))
    counts = Counter(r.source_archive for r in result.records)
    per_archive = ", ".join(
        f"{a.source_archive.value}: {counts[a.source_archive]} PDFs "
        f"({a.non_pdf_members} non-PDF members)"
        for a in result.meta.archives
    )
    multi = sum(len(r.letter_ids) > 1 for r in result.records)
    orphan = sum(not r.letter_ids for r in result.records)
    typer.echo(
        f"openFDA CRL PDFs for letters export {result.meta.letters_export_date}: "
        f"{result.meta.record_count} PDFs ({per_archive}); {multi} hold more than one letter, "
        f"{orphan} match no letter; {result.letters_without_pdf} letters have no PDF"
    )


@catalog_app.command("fda-guidance")
def catalog_fda_guidance(
    raw_dir: RawDir = Path("data/raw"), manifest_dir: ManifestDir = Path("data/manifests")
) -> None:
    """Snapshot FDA's official (current-only) guidance catalog."""
    try:
        meta = ingest_fda_guidance(raw_dir, manifest_dir).meta
    except (SnapshotError, DownloadError, FileNotFoundError) as exc:
        _fail(exc, "catalog fda-guidance")
    typer.echo(
        f"FDA guidance catalog {meta.fetch_date}: {meta.record_count} records "
        f"({meta.final_count} final, {meta.draft_count} draft), "
        f"{meta.with_pdf_count} with a PDF, {meta.without_issue_date_count} without an issue date, "
        f"{meta.records_without_link} records without a title link (excluded) "
        f"(sha256 {meta.source_sha256[:12]})"
    )


@catalog_app.command("cfr")
def catalog_cfr(
    raw_dir: RawDir = Path("data/raw"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text (never committed).")] = (
        Path("data/interim")
    ),
    catalog_dir: CatalogDir = Path("data/catalogs"),
    letters_export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = (
        "2026-10-05"
    ),
) -> None:
    """Snapshot, as of each letter date, whether the CFR sections the letters cite exist."""
    try:
        res = build_cfr_catalog(
            raw_dir,
            manifest_dir,
            interim_dir,
            letters_export,
            EcfrClient(raw_dir),
            catalog_dir=catalog_dir,
        )
    except (EcfrError, SnapshotError, DownloadError, FileNotFoundError) as exc:
        _fail(exc, "catalog cfr")
    m = res.meta
    typer.echo(
        f"eCFR catalog for letters export {m.letters_export_date}: {len(m.parts)} parts, "
        f"earliest history {m.earliest_history}; {m.sections_cited} sections cited, "
        f"{m.sections_needed} in covered parts; {m.record_count} (section, date) rows: "
        f"{m.exists_count} exist, {m.absent_count} absent, {m.unknown_count} unknown, "
        f"{m.clamped_count} clamped; {m.texts_fetched} section texts"
    )
    for a in res.absent:
        typer.echo(f"absent: {a.letter_id} {a.section} as of {a.letter_date}")


@catalog_app.command("ich")
def catalog_ich(
    raw_dir: RawDir = Path("data/raw"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text (never committed).")] = (
        Path("data/interim")
    ),
    seed: Annotated[Path, typer.Option(help="Committed ICH seed list.")] = SEED_PATH,
    letters_export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = (
        "2026-10-05"
    ),
) -> None:
    """Build the verified ICH guideline catalog; it must cover every code the letters cite."""
    try:
        cited = {
            code
            for letter in included_letters(manifest_dir, interim_dir, letters_export)
            for code in ich_codes_in(letter.text)
        }
        meta, _ = build_ich_catalog(
            raw_dir, manifest_dir, seed, cited, date.fromisoformat(letters_export)
        )
    except (IchCatalogError, SnapshotError, DownloadError, FileNotFoundError) as exc:
        _fail(exc, "catalog ich")
    typer.echo(
        f"ICH catalog {meta.fetch_date}: {meta.record_count} codes, "
        f"{meta.verified_count} verified, "
        f"{len(meta.unverified)} unverified; {len(meta.cited_codes)} codes cited by the letters"
    )
    for code, why in meta.unverified.items():
        typer.echo(f"unverified: {code}: {why}")


@references_app.command("letters")
def references_letters(
    catalog_dir: CatalogDir = Path("data/catalogs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text (never committed).")] = (
        Path("data/interim")
    ),
    report_path: Annotated[Path, typer.Option(help="Committed resolution report.")] = Path(
        "reports/reference-resolution.md"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Resolve every citation in every included letter; write the inventory and report."""
    try:
        res = build_inventory(catalog_dir, manifest_dir, interim_dir, report_path, export)
    except (CatalogsMissingError, SnapshotError, DownloadError, FileNotFoundError) as exc:
        _fail(exc, "references letters")
    by = Counter(r.status.value for r in res.rows)
    typer.echo(
        f"{res.meta.letter_count} letters, {res.meta.record_count} references: "
        + ", ".join(f"{k} {by[k]}" for k in sorted(by))
        + f"; wrote {report_path}"
    )


@corpus_app.command("fetch")
def corpus_fetch(
    raw_dir: RawDir = Path("data/raw"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    catalog_dir: CatalogDir = Path("data/catalogs"),
    config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    version: Annotated[str, typer.Option(help="Corpus version label.")] = "v1",
    profile: Annotated[
        str | None, typer.Option(help="Override the config profile: full | focused.")
    ] = None,
    refreeze: Annotated[
        bool,
        typer.Option(help="Deliberately re-freeze a changed corpus (every byte is still pinned)."),
    ] = False,
    gold_version: Annotated[
        str | None,
        typer.Option(help="Frozen gold whose cited guidance joins the corpus (C12), e.g. v1."),
    ] = None,
    gold_dir: Annotated[Path, typer.Option(help="Gold directory.")] = Path("data/gold"),
) -> None:
    """Fetch the corpus sources (sha-pinned, paced, resumable) and freeze their manifest."""
    try:
        cfg, _ = load_retrieval_config(config)
        if profile is not None:
            if profile not in ("full", "focused"):
                raise ValueError(f"--profile must be full or focused, not {profile!r}")
            cfg = cfg.model_copy(
                update={"corpus": cfg.corpus.model_copy(update={"profile": profile})}
            )
        catalogs = load_catalogs(manifest_dir, catalog_dir)
        gold_targets: set[str] = set()
        if gold_version is not None:
            golds = [
                g
                for split in ("test", "dev")
                if (gold_dir / gold_version / f"gold-{gold_version}-{split}.jsonl").is_file()
                for g in load_gold(
                    gold_version, split, gold_dir=gold_dir, manifest_dir=manifest_dir
                )
            ]
            if not golds:
                raise FileNotFoundError(f"no frozen gold {gold_version!r} under {gold_dir}")
            gold_targets = gold_guidance_targets(golds, (r.guidance_id for r in catalogs.guidance))
            typer.echo(f"gold {gold_version}: {len(gold_targets)} cited guidance targets")
        selection = select_documents(
            catalogs,
            load_references(manifest_dir),
            cfg,
            gold_targets=gold_targets,
            ich_dates=load_ich_dates(catalog_dir / "ich-dates.yaml"),
            ich_chains=load_ich_chains(catalog_dir / "ich-chains.yaml"),
        )
        started = time.monotonic()
        res = fetch_corpus(
            selection,
            raw_dir,
            https_open,
            manifest_dir=manifest_dir,
            version=version,
            profile=cfg.corpus.profile,
            progress=typer.echo,
            refreeze=refreeze,
        )
    except (
        CatalogsMissingError,
        CorpusSelectionError,
        GoldError,
        RetrievalConfigError,
        SnapshotError,
        DownloadError,
        FileNotFoundError,
        IchDatesError,
        ValueError,
    ) as exc:
        _fail(exc, "corpus fetch")
    typer.echo(
        f"profile {cfg.corpus.profile}: {len(selection)} documents; fetched {res.fetched}, "
        f"reused {res.reused}, removed-versions {res.removed}, missing {len(res.missing)}; "
        f"{res.total_bytes} bytes; {res.requests} requests; {time.monotonic() - started:.1f}s"
    )
    for source_id, why in res.missing:
        typer.echo(f"missing: {source_id}: {why}")
    if not res.complete:
        typer.echo(
            "incomplete: retryable failures remain"
            + (" (stopped after repeated failures)" if res.stopped_early else "")
            + "; the manifest was NOT written. Rerun the same command to resume.",
            err=True,
        )
        raise typer.Exit(code=2)
    typer.echo(f"wrote {res.manifest_path}")


@extract_app.command("pages")
def extract_pages_command(
    raw_dir: RawDir = Path("data/raw"),
    out_dir: Annotated[
        Path, typer.Option(help="Where per-PDF page JSONL goes (never committed).")
    ] = Path("data/interim/pages"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    letters_export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = (
        "2026-10-05"
    ),
) -> None:
    """Extract per-page text from stored PDFs, OCR'ing thin or image-heavy pages."""
    try:
        engine = TesseractEngine()
    except OcrUnavailableError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    records = load_pdf_records(manifest_dir, date.fromisoformat(letters_export))
    try:
        st = extract_all(records, raw_dir, out_dir, engine)
    except PdfExtractionError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"PDFs: {st.pdfs_done} extracted, {st.pdfs_skipped} skipped; pages: {st.pages}; "
        f"OCR'd pages: {st.ocr_pages}; pages using OCR text: {st.ocr_used_pages}; "
        f"fully redacted pages: {st.fully_redacted_pages}; elapsed: {st.seconds:.1f}s"
    )


@extract_app.command("letters")
def extract_letters_command(
    raw_dir: RawDir = Path("data/raw"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    pages_dir: Annotated[
        Path, typer.Option(help="Per-PDF page JSONL from `extract pages`.")
    ] = Path("data/interim/pages"),
    interim_dir: Annotated[
        Path, typer.Option(help="Where canonical letter text goes (never committed).")
    ] = Path("data/interim"),
    report_path: Annotated[Path, typer.Option(help="Committed quality report.")] = Path(
        "reports/extraction-quality.md"
    ),
    letters_export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = (
        "2026-10-05"
    ),
) -> None:
    """Choose canonical text per included letter and write the quality manifest and report."""
    try:
        res = extract_letters(
            raw_dir,
            manifest_dir,
            pages_dir,
            interim_dir,
            report_path,
            date.fromisoformat(letters_export),
        )
    except MixedOcrEngineError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    usable = sum(r.quality.usable for r in res.results)
    typer.echo(
        f"{len(res.results)} included letters, {usable} usable; "
        f"M0 {'PASS' if res.m0_pass else 'FAIL'}; wrote {res.manifest_path} and {res.report_path}"
    )


@corpus_app.command("build")
def corpus_build(
    raw_dir: RawDir = Path("data/raw"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    catalog_dir: CatalogDir = Path("data/catalogs"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    version: Annotated[str, typer.Option(help="Corpus version label.")] = "v1",
    inputs_dir: Annotated[Path, typer.Option(help="Committed OCR text for scanned PDFs.")] = Path(
        "data/corpus-inputs"
    ),
) -> None:
    """Chunk the frozen sources offline (no network, no Tesseract) and freeze the manifests."""
    try:
        cfg, _ = load_retrieval_config(config)
        rows, sources_meta = load_sources(manifest_dir, version)
        catalogs = load_catalogs(manifest_dir, catalog_dir)
        titles = {guidance_doc_id(g.guidance_id): g.title for g in catalogs.guidance}
        titles.update({ich_doc_id(r.code): r.title for r in catalogs.ich})
        inputs = {
            "corpus_sources": sources_meta.manifest_sha256,
            "ich_dates": sha256_file(catalog_dir / "ich-dates.yaml"),
            "ich_chains": sha256_file(catalog_dir / "ich-chains.yaml"),
            **{p.name: sha256_file(p) for p in sorted(manifest_dir.glob("catalog-*.jsonl"))},
        }
        started = time.monotonic()
        res = build_corpus(
            rows,
            titles,
            raw_dir,
            manifest_dir,
            corpus_dir,
            cfg.chunking,
            version=version,
            profile=cfg.corpus.profile,
            config_sha256=chunking_sha256(cfg.chunking),
            ocr=load_ocr(inputs_dir),
            inputs_sha256=inputs,
            progress=typer.echo,
        )
    except (
        CatalogsMissingError,
        CorpusBuildError,
        OcrInputError,
        RetrievalConfigError,
        SnapshotError,
        FileNotFoundError,
        IchDatesError,
        ValueError,
    ) as exc:
        _fail(exc, "corpus build")
    st = res.stats
    typer.echo(
        f"{res.meta.doc_count} documents, {res.meta.chunk_count} chunks "
        f"({len(st.missing)} sources missing, {len(st.removed)} removed eCFR versions); "
        f"OCR pages {st.ocr_pages}; {time.monotonic() - started:.1f}s"
    )
    for kind in sorted(st.docs_by_kind):
        typer.echo(
            f"{kind}: {st.docs_by_kind[kind]} documents, {st.chunks_by_kind[kind]} chunks, "
            f"approx tokens {distribution(st.tokens_by_kind.get(kind, []))}"
        )
    every = [t for ts in st.tokens_by_kind.values() for t in ts]
    typer.echo(f"all: approx tokens {distribution(every)}; below-min chunks {st.below_min_chunks}")
    typer.echo(
        f"ICH date cross-check (yaml vs page-1 line): {dict(sorted(st.ich_date_check.items()))}"
    )
    typer.echo(f"documents with low-text pages: {len(st.low_text_docs)}")
    typer.echo(f"table-of-contents regions dropped: {st.toc_regions} ({st.toc_chars} chars)")
    typer.echo(f"chunks by indexability: {dict(sorted(st.skip_reasons.items()))}")
    typer.echo(f"OCR: {st.ocr_pages} pages; recovered {len(st.ocr_recovered)} documents")
    for doc_id, why in sorted(st.no_text.items()):
        typer.echo(f"no text: {doc_id}: {why}")
    typer.echo(f"wrote {res.docs_path}, {res.chunks_path}, {res.meta_path}")


@retrieval_app.command("index")
def retrieval_index(
    manifest_dir: ManifestDir = Path("data/manifests"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    indexes_dir: Annotated[Path, typer.Option(help="Embeddings (never committed).")] = Path(
        "data/indexes"
    ),
    config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    version: Annotated[str, typer.Option(help="Corpus version label.")] = "v1",
    device: Annotated[str, typer.Option(help="auto, cpu, mps or cuda.")] = "auto",
    check_sample_n: Annotated[
        int,
        typer.Option(
            "--check-sample",
            min=0,
            help="Re-encode N seeded chunks against the existing embeddings; no rebuild.",
        ),
    ] = 0,
    batch: Annotated[int, typer.Option(min=1, help="Texts per encode call.")] = 256,
    shard_size: Annotated[int, typer.Option(min=1, help="Chunks per resumable shard.")] = 2048,
) -> None:
    """Embed every indexable chunk with BGE-M3 (resumable; reruns continue from the shards)."""
    try:
        cfg, cfg_sha = load_retrieval_config(config)
        d = cfg.dense
        if d.revision is None:
            raise RetrievalError("dense.revision is not pinned in the config")
        out = index_dir(indexes_dir, version, d.model, d.revision)
        meta_path = index_meta_path(manifest_dir, version, d.revision)
        store = ChunkStore.load(corpus_dir, manifest_dir, version, cfg.pit)
        typer.echo(f"{len(store)} indexable chunks (corpus {version}, verified)")
        if check_sample_n:
            encoder = SentenceTransformerEncoder(cfg, device)
            loaded = load_dense_index(store, cfg, encoder, meta_path, out / "embeddings.npy")
            for warning in loaded.warnings:
                typer.echo(f"warning: {warning}")
            res = check_sample(
                store,
                encoder,
                loaded.retriever.embeddings,
                check_sample_n,
                cfg.m1.query_seed,
                PROBE_QUERIES,
            )
            typer.echo(
                f"re-encoded {res.sampled} chunks on {encoder.device}: min cosine "
                f"{res.min_cosine:.6f}; top-8 overlap over {res.probe_queries} probes: "
                f"mean {res.mean_top8_overlap:.2f}, min {res.min_top8_overlap}"
            )
            return
        encoder = SentenceTransformerEncoder(cfg, device)
        typer.echo(f"encoder ready on {encoder.device} (dim {encoder.dim}); embedding...")
        meta = build_dense_index(
            store,
            encoder,
            cfg,
            cfg_sha,
            version,
            out,
            device=encoder.device,
            batch=batch,
            shard_size=shard_size,
            progress=lambda m: typer.echo(m),
        )
        atomic_write_text(meta_path, meta.model_dump_json(indent=2) + "\n")
        shutil.rmtree(out / "shards")
    except (
        DenseUnavailableError,
        RetrievalConfigError,
        RetrievalError,
        WeightsError,
        CorpusBuildError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        _fail(exc, "retrieval index")
    typer.echo(
        f"embeddings {meta.shape} sha256 {meta.embeddings_sha256}; device {meta.device}; "
        f"{meta.chunks_per_second} chunks/s over {meta.encode_seconds}s; wrote {meta_path}"
    )


@retrieval_app.command("eval")
def retrieval_eval(
    gold: Annotated[
        str | None, typer.Option("--gold", help="Frozen gold version; its DEV split only.")
    ] = None,
    dev_gold: Annotated[
        Path | None, typer.Option(help="An `annotate import` dev gold file (unfrozen is fine).")
    ] = None,
    corpus: Annotated[str, typer.Option(help="Corpus version label.")] = "v1",
    retrievers: Annotated[str, typer.Option(help="Comma list of bm25, dense, hybrid.")] = (
        "bm25,dense,hybrid"
    ),
    letters: Annotated[
        str | None, typer.Option(help="`pilot`: only the pilot selection's letters.")
    ] = None,
    silver: Annotated[
        bool,
        typer.Option(
            "--silver",
            help="DIAGNOSTIC, never M1: recall against letter-cited references of the pilot "
            "letters (needs --letters pilot).",
        ),
    ] = False,
    out: Annotated[Path | None, typer.Option(help="Report path (text-free).")] = None,
    manifest_dir: ManifestDir = Path("data/manifests"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    indexes_dir: Annotated[Path, typer.Option(help="Embeddings (never committed).")] = Path(
        "data/indexes"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    interim_dir: InterimDir = Path("data/interim"),
    config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = DEFAULT_EXPORT,
    device: Annotated[str, typer.Option(help="auto, cpu, mps or cuda.")] = "auto",
) -> None:
    """Recall@k and MRR of the retrievers on DEV gold; the M1 gate. Dev only: no split option."""
    try:
        if letters not in (None, "pilot"):
            raise RetrievalEvalError("--letters accepts only `pilot`")
        if silver and (gold is not None or dev_gold is not None):
            raise RetrievalEvalError("--silver is a diagnostic: it takes no gold source")
        if silver and letters != "pilot":
            raise RetrievalEvalError("--silver runs on the pilot letters only: add --letters pilot")
        if gold is not None and dev_gold is not None:
            raise RetrievalEvalError("give exactly one of --gold and --dev-gold")
        if silver and out is not None and out.name.startswith("retrieval-m1"):
            raise RetrievalEvalError(
                "a silver report must not use a retrieval-m1* file name (that name is the gate's)"
            )
        names = [n.strip() for n in retrievers.split(",") if n.strip()]
        pilot = pilot_letters(manifest_dir, export)
        guard_dev_letters(pilot, manifest_dir, export)  # before any corpus or index work
        target = out or Path(f"reports/retrieval-{'silver' if silver else 'm1'}-{corpus}.md")
        cfg, cfg_sha = load_retrieval_config(config)
        golds = []
        if not silver and (gold is not None or dev_gold is not None):
            golds = load_dev_gold(
                gold_version=gold,
                dev_gold_path=dev_gold,
                manifest_dir=manifest_dir,
                export=export,
                gold_dir=gold_dir,
            )
        if not silver and not golds and (gold is not None or dev_gold is not None):
            raise RetrievalEvalError("the explicit gold source yields 0 dev letters")
        # names the label source and refuses a human/AI mix, before any corpus work
        label = (
            gold_source_label(golds, gold=gold, dev_gold=dev_gold, gold_dir=gold_dir)
            if golds
            else ""
        )
        if not silver and not golds:
            line = not_evaluated_line(len(pilot))
            ctx = report_context(
                cfg, cfg_sha, manifest_dir=manifest_dir, version=corpus,
                gold_label="none (no dev gold available)", silver=False, r=None,
            )  # fmt: skip
            text = render_report(
                ctx, {}, skipped={}, m1=None, pit=PitExclusions({}, ()), status_line=line
            )
            atomic_write_text(target, text)
            typer.echo(line)
            typer.echo(f"wrote {target}")
            return
        store = ChunkStore.load(corpus_dir, manifest_dir, corpus, cfg.pit)
        built = build_retrievers(
            names, store, cfg, version=corpus, manifest_dir=manifest_dir,
            indexes_dir=indexes_dir, device=device,
        )  # fmt: skip
        meta = load_letter_meta(manifest_dir, export)
        wanted = pilot if letters == "pilot" else None
        if silver:
            queries = silver_queries(
                pilot, store, cfg, manifest_dir=manifest_dir, interim_dir=interim_dir,
                meta=meta, export=export,
            )  # fmt: skip
            label = "SILVER: letter-cited resolved references of the pilot letters (not gold)"
        else:
            queries = eval_queries(golds, store, cfg, letters=wanted, meta=meta)
        ctx = report_context(
            cfg, cfg_sha, manifest_dir=manifest_dir, version=corpus, gold_label=label,
            silver=silver, r=built,
        )  # fmt: skip
        text, lines = run_evaluation(
            queries, built, ctx, cfg, pilot=pilot,
            gold_letter_ids=None if silver else {g.letter_id for g in golds}, store=store,
        )  # fmt: skip
        atomic_write_text(target, text)
    except (
        RetrievalEvalError,
        GoldError,
        SplitError,
        RetrievalConfigError,
        RetrievalError,
        CorpusBuildError,
        TaskExportError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        _fail(exc, "retrieval eval")
    for line in lines:
        typer.echo(line)
    typer.echo(f"wrote {target}")


def _override_models(m: RunMatrix, models: str | None) -> RunMatrix:
    """``--models``: the matrix with its model list replaced by a comma list of aliases."""
    if models is None:
        return m
    aliases = [a.strip() for a in models.split(",") if a.strip()]
    if not aliases:
        raise MatrixError("--models lists no model alias")
    if dupes := sorted({a for a in aliases if aliases.count(a) > 1}):
        raise MatrixError(f"--models lists {dupes} more than once")
    return m.model_copy(update={"models": aliases})


@retrieval_app.command("contexts")
def retrieval_contexts(
    matrix: Annotated[str | None, typer.Option(help="Matrix name in configs/runs.yaml.")] = None,
    items: Annotated[
        str | None,
        typer.Option(help="Instead of a matrix: `gold:<version>:<split>` or `dev-gold:<path>`."),
    ] = None,
    condition: Annotated[str, typer.Option(help="retrieval or oracle.")] = "retrieval",
    model: Annotated[
        str | None, typer.Option(help="Only the #d contexts of this model (RETRIEVAL).")
    ] = None,
    models: Annotated[
        str | None, typer.Option(help="Comma list of aliases (default: matrix), as in `run`.")
    ] = None,
    corpus: Annotated[str, typer.Option(help="Corpus version (with --items).")] = "v1",
    retriever: Annotated[str, typer.Option(help="bm25, dense or hybrid (with --items).")] = (
        "hybrid"
    ),
    model_version: Annotated[
        str | None, typer.Option(help="Pinned version of the T1 cache; default: discovered.")
    ] = None,
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache (never committed).")] = Path("runs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    indexes_dir: Annotated[Path, typer.Option(help="Embeddings (never committed).")] = Path(
        "data/indexes"
    ),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts (C1).")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    interim_dir: InterimDir = Path("data/interim"),
    config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = DEFAULT_EXPORT,
    device: Annotated[str, typer.Option(help="auto, cpu, mps or cuda.")] = "auto",
    models_path: Annotated[Path, typer.Option(help="Model aliases.")] = Path("configs/models.yaml"),
) -> None:
    """Build and freeze the condition contexts (text-free) with provenance.

    Dev RETRIEVAL #d bundles go to data/manifests/contexts/ (committed); every #g and every test
    bundle goes to git-ignored data/contexts/. Test needs frozen gold and its tag (C2). ORACLE
    uses #g items only (C13). A frozen file is never overwritten.
    """
    started = time.monotonic()
    try:
        if (matrix is None) == (items is None):
            raise MatrixError("give exactly one of --matrix and --items")
        cond = Condition(condition) if condition in ("retrieval", "oracle") else None
        if cond is None:
            raise MatrixError("--condition must be retrieval or oracle")
        if matrix is not None:
            m, _ = load_matrix(matrix_path, matrix)
        else:
            m = matrix_from_items(str(items), cond, corpus, retriever)
        m = _override_models(m, models)
        require_default_inputs(m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export)
        cfgs = load_models(models_path)
        if unknown := sorted(set(m.models) - cfgs.keys()):
            raise MatrixError(f"unknown model aliases {unknown} (see {models_path})")
        results = generate_contexts(
            m, cond, models=[model] if model else None, runs_dir=runs_dir,
            manifest_dir=manifest_dir, corpus_dir=corpus_dir, indexes_dir=indexes_dir,
            gold_dir=gold_dir, interim_dir=interim_dir, export=export, config_path=config,
            contexts_root=contexts_dir,
            tag_exists=git_tag_exists, device=device, model_version=model_version,
            schemas=output_schemas(cfgs), cfgs=cfgs,
        )  # fmt: skip
    except _CLI_ERRORS as exc:
        _fail(exc, "retrieval contexts")
    for r in results:
        typer.echo(f"{r.status}: {r.path} ({r.n_items} items, {r.meta.retriever}, {r.meta.inputs})")
        for item_id, why in sorted(r.meta.skipped.items()):
            typer.echo(f"  skipped {item_id}: {why}")
    typer.echo(f"wall time {time.monotonic() - started:.1f}s")


@corpus_app.command("ocr")
def corpus_ocr(
    raw_dir: RawDir = Path("data/raw"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    inputs_dir: Annotated[Path, typer.Option(help="Committed OCR text for scanned PDFs.")] = Path(
        "data/corpus-inputs"
    ),
    version: Annotated[str, typer.Option(help="Corpus version label.")] = "v1",
    refresh: Annotated[
        bool, typer.Option(help="Re-run Tesseract (slow) and rewrite the committed OCR text.")
    ] = False,
    fingerprint_only: Annotated[
        bool, typer.Option(help="Only rewrite the engine fingerprint in the OCR meta.")
    ] = False,
) -> None:
    """List scanned guidance PDFs (no text layer); with --refresh, OCR them deliberately."""
    try:
        rows, _ = load_sources(manifest_dir, version)
        scanned: dict[str, bytes] = {}
        for row in rows:
            if row.kind != "fda_guidance" or row.status != "ok" or not row.sha256:
                continue
            path = source_file(raw_dir, row.kind, row.source_id, row.doc_id, row.version, row.url)
            data = path.read_bytes()
            try:
                empty = not document_text(data).text.strip()
            except TextExtractionError:
                empty = False
            if empty:
                scanned[row.sha256] = data
        store = load_ocr(inputs_dir)
        have = len(store.meta.files) if store else 0
        typer.echo(f"{len(scanned)} scanned PDFs; {have} committed OCR files")
        if fingerprint_only:
            update_fingerprint(inputs_dir, PinnedTesseract().fingerprint)
            typer.echo("rewrote the OCR engine fingerprint; the text is unchanged")
            return
        if not refresh:
            return
        engine = PinnedTesseract()
        for line in refresh_ocr(scanned, inputs_dir, engine, engine.fingerprint, ocr_page_texts):
            typer.echo(line)
    except (CorpusBuildError, OcrInputError, OcrUnavailableError, OSError, ValueError) as exc:
        _fail(exc, "corpus ocr")
    typer.echo(f"wrote {inputs_dir}/ocr-v1 ({engine.name})")


@corpus_app.command("verify")
def corpus_verify(
    manifest_dir: ManifestDir = Path("data/manifests"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    version: Annotated[str, typer.Option(help="Corpus version label.")] = "v1",
) -> None:
    """Re-hash the local chunk texts against the committed manifest and report mismatches."""
    try:
        res = verify_corpus(manifest_dir, corpus_dir, version)
    except (CorpusBuildError, SnapshotError, OSError, ValueError) as exc:
        _fail(exc, "corpus verify")
    for line in res.mismatches[:50]:
        typer.echo(f"MISMATCH {line}", err=True)
    if res.mismatches:
        typer.echo(f"{len(res.mismatches)} mismatches in {res.chunks_checked} chunks", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"clean: {res.docs_checked} documents, {res.chunks_checked} chunks match")


@pilot_app.callback()
def pilot(
    ctx: typer.Context,
    model: Annotated[str, typer.Option(help="Alias in configs/models.yaml.")] = (
        "ollama-crl-qwen2.5-14b-16k"
    ),
    t1_prompt: Annotated[str, typer.Option(help="T1 prompt (prompts/<name>.md).")] = T1_PROMPT,
    n: Annotated[int, typer.Option(help="Letters: n/2 per archive.")] = 10,
    seed: Annotated[int, typer.Option(help="Selection seed.")] = DEFAULT_SEED,
    trials: Annotated[int, typer.Option(help="Trials per item (pilot: 1).")] = 1,
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
    models_path: Annotated[Path, typer.Option(help="Model aliases.")] = Path("configs/models.yaml"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text (never committed).")] = (
        Path("data/interim")
    ),
    catalog_dir: CatalogDir = Path("data/catalogs"),
    runs_dir: Annotated[Path, typer.Option(help="Cache and ledger (never committed).")] = Path(
        "runs"
    ),
    reports_dir: Annotated[Path, typer.Option(help="Committed reports.")] = Path("reports"),
    annotation_dir: Annotated[Path, typer.Option(help="Committed audit sheets.")] = Path(
        "annotation"
    ),
    fixtures_dir: Annotated[Path, typer.Option(help="Committed text-free scored fixtures.")] = (
        FIXTURE_DIR
    ),
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Render from cached records alone: no provider calls, model_version taken "
            "from the records; refuses (naming the items) if the cache is incomplete.",
        ),
    ] = False,
    model_version: Annotated[
        str | None, typer.Option(help="--offline only: pick one version if the cache has several.")
    ] = None,
) -> None:
    """Select letters, run the pilot against a model, and write the text-free report."""
    if ctx.invoked_subcommand is not None:
        return
    try:
        load_prompt(t1_prompt)  # fail early and in one line on a bad prompt name
        models = load_models(models_path)
        if model not in models:
            raise ProviderError(f"unknown model {model!r}; have {sorted(models)}")
        cfg = models[model]
        if not offline:  # C8: the pilot calls a model, so it is local and unbilled only
            check_billing(cfg, allow_paid=False, budget_usd=None)
        chosen = select_letters(load_candidates(manifest_dir, export), n, seed)
        write_selection(
            manifest_dir / f"pilot-selection-{export}.json",
            selection_payload(chosen, n, seed, export),
        )
        texts = load_letter_texts(interim_dir, export, [c.letter_id for c in chosen])
        catalogs = load_catalogs(manifest_dir, catalog_dir)
        if offline:
            result = run_pilot_offline(
                cfg,
                chosen,
                texts,
                RunStore(runs_dir),
                trials,
                t1_prompt=t1_prompt,
                model_version=model_version,
            )
        else:
            with OpenAICompatibleProvider(cfg) as provider:
                result = run_pilot(
                    provider, cfg, chosen, texts, RunStore(runs_dir), trials, t1_prompt=t1_prompt
                )
        report = reports_dir / report_name(model, t1_prompt)
        headings = load_cfr_headings(manifest_dir)
        scored = build_scored(result, catalogs, export, seed, headings)
        write_report(report, render_scored(scored))
        fixture = fixtures_dir / fixture_name(model, t1_prompt)
        write_fixture(fixture, scored)
        audit = annotation_dir / audit_name(
            model, t1_prompt.rsplit(".", 1)[-1], t1_default=t1_prompt == T1_PROMPT
        )
        write_reference_audit(audit, reference_rows(result, catalogs, headings)[0])
    except (
        ProviderError,
        SelectionError,
        TrialConfigError,
        CatalogsMissingError,
        SnapshotError,
        AuditMergeError,
        FileNotFoundError,
        OfflineIncompleteError,
        CacheError,
        PromptError,
    ) as exc:
        _fail(exc, "pilot")
    new = result.t1_summary.new + result.t23_summary.new
    calls = result.t1_summary.provider_calls + result.t23_summary.provider_calls
    typer.echo(
        f"pilot {model}: {new} new items, {calls} provider calls; wrote {report}, {audit} "
        f"and {fixture}"
    )


@pilot_app.command("report-from-fixture")
def pilot_report_from_fixture(
    fixture: Annotated[Path, typer.Argument(help="data/fixtures/pilot-scored-*.jsonl")],
    out: Annotated[
        Path | None, typer.Option(help="Write the report here instead of stdout.")
    ] = None,
) -> None:
    """Recompute every pilot table from a text-free scored fixture alone.

    Needs no letters, no runs, no catalogs and no model server; the output is byte-identical to
    the committed report the fixture was written with.
    """
    try:
        text = render_scored(load_fixture(fixture))
    except FixtureError as exc:
        _fail(exc, "pilot report-from-fixture")
    if out is None:
        typer.echo(finalize(text), nl=False)
    else:
        write_report(out, text)
        typer.echo(f"wrote {out}")


@pilot_app.command("export-template")
def pilot_export_template(
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
    manifest_dir: ManifestDir = Path("data/manifests"),
    out: Annotated[Path, typer.Option(help="Committed gold template.")] = Path(
        "annotation/pilot-gold-template.csv"
    ),
    letters: Annotated[int, typer.Option(help="How many letters (stratified).")] = 3,
    seed: Annotated[int, typer.Option(help="Seed for the stratified choice.")] = DEFAULT_SEED,
) -> None:
    """Write the hand-segmentation CSV (empty rows) for the first selected letters."""
    try:
        ids = gold_letters(
            load_selection(manifest_dir / f"pilot-selection-{export}.json"), seed, letters
        )
    except FileNotFoundError as exc:
        _fail(exc, "pilot export-template")
    write_gold_template(out, ids)
    typer.echo(f"wrote {out} for {', '.join(ids)}")


runs_app = typer.Typer(no_args_is_help=True, help="Inspect the run cache.")
app.add_typer(runs_app, name="runs")


@runs_app.command("missing")
def runs_missing(
    pilot: Annotated[
        Path, typer.Option(help="Pilot selection, data/manifests/pilot-selection-*.json.")
    ],
    model: Annotated[str, typer.Option(help="Alias in configs/models.yaml.")],
    t1_prompt: Annotated[str, typer.Option(help="T1 prompt (prompts/<name>.md).")] = T1_PROMPT,
    trials: Annotated[int, typer.Option(help="Trials per item.")] = 1,
    model_version: Annotated[
        str | None,
        typer.Option(help="Pinned version to check; default: discovered from the cache."),
    ] = None,
    export: Annotated[str, typer.Option(help="Letters export (T1 input hashes).")] = "2026-10-05",
    interim_dir: Annotated[Path, typer.Option(help="Letter text; absent: T1 inputs unchecked.")] = (
        Path("data/interim")
    ),
    runs_dir: Annotated[Path, typer.Option(help="Cache and ledger (never committed).")] = Path(
        "runs"
    ),
    out: Annotated[
        Path | None, typer.Option(help="CSV (default: runs/missing-<model>-t1vN.csv, git-ignored).")
    ] = None,
) -> None:
    """List expected pilot (item, trial) runs with no usable cached record.

    Reasons: `absent` (nothing cached; errors are uncached, so a failed call shows up here) and
    `error` (a cached record whose status is error). T2+T3 items are derived from the cached T1
    outputs, so a letter without a T1 record is listed for T1 only.
    """
    try:
        ids = list(load_selection(pilot))
        store = RunStore(runs_dir)
        version = model_version or discover_model_version(
            store.cache, model, load_prompt(t1_prompt), ids
        )
        try:
            texts: dict[str, str] | None = load_letter_texts(interim_dir, export, ids)
        except (FileNotFoundError, SelectionError):
            texts = None
        expected = expected_pilot_runs(
            ids, model, version, trials, store.cache, t1_prompt, texts=texts
        )
        missing = missing_runs(expected, store.cache)
        bad = store.cache.invalid_files()
    except (
        FileNotFoundError,
        KeyError,
        CacheError,
        ProviderError,
        OfflineIncompleteError,
        PromptError,
    ) as exc:
        _fail(exc, "runs missing")
    if texts is None:
        typer.echo("note: no letter text; T1 input hashes were not checked", err=True)
    if bad:
        typer.echo(
            f"warning: {len(bad)} unreadable or invalid cache files skipped, e.g. {bad[0]}",
            err=True,
        )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("item_id", "task", "condition", "model", "trial", "reason"))
    for m in missing:
        writer.writerow((m.item_id, m.task.value, m.condition.value, m.model, m.trial, m.reason))
    path = out or runs_dir / f"missing-{model}-t1{t1_prompt.rsplit('.', 1)[-1]}.csv"
    atomic_write_text(path, buf.getvalue())
    by_reason = Counter(m.reason for m in missing)
    typer.echo(
        f"{model} @ {version}: expected {len(expected)} runs, missing {len(missing)} "
        f"(absent {by_reason['absent']}, error {by_reason['error']}); wrote {path}"
    )


@app.command("run")
def run_matrix_cmd(
    matrix: Annotated[str, typer.Option(help="Matrix name in configs/runs.yaml.")],
    models: Annotated[str | None, typer.Option(help="Comma list of aliases (default: matrix).")] = (
        None
    ),
    models_path: Annotated[Path, typer.Option(help="Model aliases.")] = Path("configs/models.yaml"),
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache and ledger (never committed).")] = Path(
        "runs"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Plan only: no network, no provider.")
    ] = False,
    model_version: Annotated[
        str | None, typer.Option(help="Pinned version; default: discovered from the cache.")
    ] = None,
    allow_paid: Annotated[bool, typer.Option("--allow-paid", help="Allow billed models.")] = False,
    budget_usd: Annotated[float | None, typer.Option(help="Spending cap for --allow-paid.")] = None,
    allow_unannotated_dev: Annotated[
        bool, typer.Option("--allow-unannotated-dev", help="Permit `letters: all` (C3).")
    ] = False,
    offline: Annotated[
        bool, typer.Option("--offline", help="Render the report from the cache; no provider.")
    ] = False,
    manifest_dir: ManifestDir = Path("data/manifests"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts (C1).")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    interim_dir: InterimDir = Path("data/interim"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    retrieval_config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    reports_dir: Annotated[Path, typer.Option(help="Dev reports (committed).")] = Path("reports"),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = DEFAULT_EXPORT,
) -> None:
    """Run an experiment matrix, plan it (`--dry-run`) or re-render its report (`--offline`)."""
    try:
        m, matrix_sha = load_matrix(
            matrix_path, matrix, allow_unannotated_dev=allow_unannotated_dev
        )
        m = _override_models(m, models)
        require_default_inputs(m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export)
        cfgs = load_models(models_path)
        unknown = sorted(set(m.models) - cfgs.keys())
        if unknown or not m.models:
            raise ProviderError(f"unknown model aliases {unknown} (see {models_path})")
        if dry_run and offline:
            raise MatrixError("--dry-run and --offline are exclusive")
        run_matrix(
            m, matrix_sha, cfgs, dry=dry_run, offline=offline, allow_paid=allow_paid,
            budget_usd=budget_usd, model_version=model_version, runs_dir=runs_dir,
            manifest_dir=manifest_dir, gold_dir=gold_dir, contexts_dir=contexts_dir,
            interim_dir=interim_dir, corpus_dir=corpus_dir, retrieval_config=retrieval_config,
            reports_dir=reports_dir, export=export, tag_exists=git_tag_exists,
            provider_factory=lambda a: OpenAICompatibleProvider(cfgs[a]),
            echo=typer.echo, echo_err=lambda t: typer.echo(t, err=True),
        )  # fmt: skip
    except _CLI_ERRORS as exc:
        _fail(exc, "run")


demo_app = typer.Typer(no_args_is_help=True, help="Replay one letter's cached pipeline outputs.")
app.add_typer(demo_app, name="demo")

_DEMO_ERRORS: tuple[type[Exception], ...] = (*_CLI_ERRORS, DemoError)
_DemoMatrix = Annotated[
    list[str] | None, typer.Option("--matrix", help="Matrix(es); default smoke-dev, smoke-dev-t4.")
]
_DemoModel = Annotated[str | None, typer.Option(help="Model alias (default: the matrix's first).")]
_DemoVersion = Annotated[str | None, typer.Option(help="Pinned model version (default: cache).")]
_DemoCondition = Annotated[Condition, typer.Option(help="Condition to show.")]
_DemoTrial = Annotated[int, typer.Option(help="Trial of the T2/T4 records (T1 is trial 0).")]
_DemoRuns = Annotated[Path, typer.Option(help="Cache and ledger (read only).")]
_DemoMatrixPath = Annotated[Path, typer.Option(help="Run matrices.")]
_DemoModelsPath = Annotated[Path, typer.Option(help="Model aliases.")]
_DemoInterim = Annotated[Path, typer.Option(help="Letter text; absent: no page or offset.")]
_DemoCorpus = Annotated[Path, typer.Option(help="Chunk text; absent: citation text unavailable.")]
_DemoContexts = Annotated[Path, typer.Option(help="Frozen retrieval contexts.")]
_DemoExport = Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")]


def _demo_settings(
    matrix: list[str] | None, model: str | None, model_version: str | None,
    condition: Condition, trial: int, runs_dir: Path, matrix_path: Path, models_path: Path,
    manifest_dir: Path, interim_dir: Path, corpus_dir: Path, contexts_dir: Path, export: str,
) -> DemoSettings:  # fmt: skip
    return DemoSettings(
        runs_dir=runs_dir, matrix_path=matrix_path, models_path=models_path,
        manifest_dir=manifest_dir, interim_dir=interim_dir, corpus_dir=corpus_dir,
        contexts_dir=contexts_dir, export=export, matrices=tuple(matrix or DEFAULT_MATRICES),
        model=model, model_version=model_version, condition=condition, trial=trial,
    )  # fmt: skip


@demo_app.command("show")
def demo_show(
    letter_id: Annotated[str, typer.Argument(help="A dev letter id.")],
    matrix: _DemoMatrix = None,
    model: _DemoModel = None,
    model_version: _DemoVersion = None,
    condition: _DemoCondition = Condition.RETRIEVAL,
    trial: _DemoTrial = 0,
    out: Annotated[Path | None, typer.Option(help="Write here instead of stdout.")] = None,
    html: Annotated[
        bool, typer.Option("--html", help="Self-contained HTML, not markdown.")
    ] = False,
    runs_dir: _DemoRuns = Path("runs"),
    matrix_path: _DemoMatrixPath = Path("configs/runs.yaml"),
    models_path: _DemoModelsPath = Path("configs/models.yaml"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: _DemoInterim = Path("data/interim"),
    corpus_dir: _DemoCorpus = Path("data/corpus"),
    contexts_dir: _DemoContexts = Path("data/contexts"),
    export: _DemoExport = DEFAULT_EXPORT,
) -> None:
    """Show one dev letter: deficiencies, categories, and plans with cited guidance (0 calls).

    Reads the run cache only. A letter outside the dev split is refused until `gold-v1` exists.
    """
    try:
        s = _demo_settings(
            matrix,
            model,
            model_version,
            condition,
            trial,
            runs_dir,
            matrix_path,
            models_path,
            manifest_dir,
            interim_dir,
            corpus_dir,
            contexts_dir,
            export,
        )
        report = assemble(letter_id, s)
    except _DEMO_ERRORS as exc:
        _fail(exc, "demo show")
    text = render_html(report) if html else render_markdown(report)
    if out is None:
        typer.echo(text, nl=False)
    else:
        atomic_write_text(out, text)
        typer.echo(f"wrote {out}")


@demo_app.command("serve")
def demo_serve(
    port: Annotated[int, typer.Option(help="Port.")] = 8765,
    host: Annotated[str, typer.Option(help="Bind address (no auth: keep it local).")] = "127.0.0.1",
    matrix: _DemoMatrix = None,
    model: _DemoModel = None,
    model_version: _DemoVersion = None,
    condition: _DemoCondition = Condition.RETRIEVAL,
    trial: _DemoTrial = 0,
    runs_dir: _DemoRuns = Path("runs"),
    matrix_path: _DemoMatrixPath = Path("configs/runs.yaml"),
    models_path: _DemoModelsPath = Path("configs/models.yaml"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: _DemoInterim = Path("data/interim"),
    corpus_dir: _DemoCorpus = Path("data/corpus"),
    contexts_dir: _DemoContexts = Path("data/contexts"),
    export: _DemoExport = DEFAULT_EXPORT,
) -> None:
    """Serve the read-only demo API (needs the `api` extra: `uv run --extra api ...`)."""
    try:
        import uvicorn

        from crl_bench.api import create_app
    except ImportError as exc:
        _fail(exc, "demo serve needs the api extra (`uv run --extra api crl-bench demo serve`)")
    s = _demo_settings(
        matrix,
        model,
        model_version,
        condition,
        trial,
        runs_dir,
        matrix_path,
        models_path,
        manifest_dir,
        interim_dir,
        corpus_dir,
        contexts_dir,
        export,
    )
    uvicorn.run(create_app(s), host=host, port=port, log_level="info")


_VERIFY_ERRORS: tuple[type[Exception], ...] = (
    *_CLI_ERRORS, DenseUnavailableError, WeightsError, VerifierConfigError, DevsetError,
)  # fmt: skip
verify_app = typer.Typer(no_args_is_help=True, help="Support verification of T4 plans.")
app.add_typer(verify_app, name="verify")


@verify_app.command("pin")
def verify_pin(
    verifier: Annotated[Path, typer.Option(help="Verifier config.")] = Path(
        "configs/verifier.yaml"
    ),
) -> None:
    """Print the pinned verifier (model, revision, weights sha256 and size); no download."""
    try:
        for line in pin_lines(verifier):
            typer.echo(line)
    except (VerifierConfigError, FileNotFoundError) as exc:
        _fail(exc, "verify pin")


@verify_app.command("run")
def verify_run(
    matrix: Annotated[str, typer.Option(help="Matrix name in configs/runs.yaml.")],
    model: Annotated[str | None, typer.Option(help="Only this model alias.")] = None,
    condition: Annotated[str, typer.Option(help="retrieval or oracle.")] = "retrieval",
    verifier: Annotated[Path, typer.Option(help="Verifier config.")] = Path(
        "configs/verifier.yaml"
    ),
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache and ledger (never committed).")] = Path(
        "runs"
    ),
    manifest_dir: ManifestDir = Path("data/manifests"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts (C1).")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    retrieval_config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = DEFAULT_EXPORT,
) -> None:
    """Score the support of the matrix's current T4 RAG records. Prints counts only."""
    try:
        lines = run_verify(
            matrix=matrix, model=model, condition=condition, verifier_path=verifier,
            matrix_path=matrix_path, runs_dir=runs_dir, cache_dir=None,
            manifest_dir=manifest_dir, gold_dir=gold_dir, contexts_dir=contexts_dir,
            corpus_dir=corpus_dir, retrieval_config=retrieval_config, export=export,
            tag_exists=git_tag_exists, verifier_factory=_minicheck,
        )  # fmt: skip
    except _VERIFY_ERRORS as exc:
        _fail(exc, "verify run")
    for line in lines:
        typer.echo(line)


devset_app = typer.Typer(no_args_is_help=True, help="The verifier dev set (human labels).")
verify_app.add_typer(devset_app, name="devset")


def _devset_source(
    matrix: str, model: str, matrix_path: Path, runs_dir: Path, manifest_dir: Path,
    gold_dir: Path, contexts_dir: Path, export: str,
) -> DevsetSource:  # fmt: skip
    return load_devset_source(
        matrix=matrix, model=model, matrix_path=matrix_path, runs_dir=runs_dir,
        manifest_dir=manifest_dir, gold_dir=gold_dir, contexts_dir=contexts_dir, export=export,
        tag_exists=git_tag_exists, cfgs=load_models(DEFAULT_MODELS_PATH),
    )  # fmt: skip


@devset_app.command("sample")
def devset_sample(
    matrix: Annotated[str, typer.Option(help="A dev T4 matrix in configs/runs.yaml.")],
    model: Annotated[str, typer.Option(help="Alias in configs/models.yaml.")],
    n: Annotated[int, typer.Option(help="Units to draw (200 for v1; fewer is a v1-smoke).")] = 200,
    seed: Annotated[int, typer.Option(help="Draw seed.")] = DEVSET_SEED,
    extend_to: Annotated[int | None, typer.Option(help="Append units up to this total.")] = None,
    devset: Annotated[str | None, typer.Option(help="Dev set label (default: by --n).")] = None,
    annotation_dir: Annotated[Path, typer.Option(help="Label sheets.")] = Path("annotation"),
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache (never committed).")] = Path("runs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts.")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Draw and freeze the dev set from dev-split T4 RAG records (a second draw refuses)."""
    try:
        src = _devset_source(matrix, model, matrix_path, runs_dir, manifest_dir, gold_dir,
                             contexts_dir, export)  # fmt: skip
        name, man, status = run_devset_sample(
            src, n=n, seed=seed, extend_to=extend_to, devset=devset, manifest_dir=manifest_dir,
            export=export, annotation_dir=annotation_dir,
        )  # fmt: skip
    except _VERIFY_ERRORS as exc:
        _fail(exc, "verify devset sample")
    typer.echo(
        f"{status} {name}: {man.n} units (shortfall {man.shortfall}), "
        f"{len(man.overlap)} in the R2 overlap"
    )


@devset_app.command("export")
def devset_export(
    devset: Annotated[str, typer.Option(help="Dev set label, e.g. v1.")],
    rater: Annotated[str, typer.Option(help="R1 or R2.")],
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache (never committed).")] = Path("runs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    annotation_dir: Annotated[Path, typer.Option(help="Label sheets.")] = Path("annotation"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts.")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store.")] = Path("data/corpus"),
    retrieval_config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Write the rater's git-ignored packet and the text-free label sheet (blank labels)."""
    try:
        man = load_devset_manifest(devset_manifest_path(manifest_dir, devset))
        src = _devset_source(man.matrix, man.model, matrix_path, runs_dir, manifest_dir, gold_dir,
                             contexts_dir, export)  # fmt: skip
        store = load_devset_chunk_store(src, corpus_dir, manifest_dir, retrieval_config)
        pkt, sheet, count = run_devset_export(
            src, man, store, rater, annotation_dir=annotation_dir
        )  # fmt: skip
    except _VERIFY_ERRORS as exc:
        _fail(exc, "verify devset export")
    typer.echo(f"wrote {pkt} (git-ignored) and {sheet}: {count} units")


@devset_app.command("import")
def devset_import(
    devset: Annotated[str, typer.Option(help="Dev set label, e.g. v1.")],
    rater: Annotated[str, typer.Option(help="R1 or R2.")],
    manifest_dir: ManifestDir = Path("data/manifests"),
    annotation_dir: Annotated[Path, typer.Option(help="Label sheets.")] = Path("annotation"),
) -> None:
    """Validate a rater's committed label sheet (complete, valid labels, exact unit set)."""
    try:
        man = load_devset_manifest(devset_manifest_path(manifest_dir, devset))
        counts = run_devset_import(man, rater, annotation_dir)
    except _VERIFY_ERRORS as exc:
        _fail(exc, "verify devset import")
    typer.echo(f"{rater} sheet valid: {counts}")


@verify_app.command("threshold")
def verify_threshold(
    devset: Annotated[str, typer.Option(help="Dev set label, e.g. v1.")],
    verifier: Annotated[Path, typer.Option(help="Verifier config.")] = Path(
        "configs/verifier.yaml"
    ),
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache (never committed).")] = Path("runs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    annotation_dir: Annotated[Path, typer.Option(help="Label sheets.")] = Path("annotation"),
    reports_dir: Annotated[Path, typer.Option(help="Reports.")] = Path("reports"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts.")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store.")] = Path("data/corpus"),
    retrieval_config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Fit and freeze the verifier threshold on the R1 labels; aggregates only."""
    try:
        man = load_devset_manifest(devset_manifest_path(manifest_dir, devset))
        src = _devset_source(man.matrix, man.model, matrix_path, runs_dir, manifest_dir, gold_dir,
                             contexts_dir, export)  # fmt: skip
        store = load_devset_chunk_store(src, corpus_dir, manifest_dir, retrieval_config)
        lock, lock_file, report = run_devset_threshold(
            man, src, store, verifier_path=verifier, runs_dir=runs_dir, manifest_dir=manifest_dir,
            annotation_dir=annotation_dir, export=export, n_resamples=N_RESAMPLES,
            reports_dir=reports_dir,
        )  # fmt: skip
    except _VERIFY_ERRORS as exc:
        _fail(exc, "verify threshold")
    typer.echo(f"tau* {lock.tau}; wrote {lock_file} and {report}")


def _minicheck(cfg: VerifierConfig) -> Verifier:
    from crl_bench.verification.minicheck import MiniCheckT5  # torch is imported lazily inside

    return MiniCheckT5(cfg)


audit_app = typer.Typer(no_args_is_help=True, help="The 60-plan human audit of T4 plans.")
app.add_typer(audit_app, name="audit")
_AUDIT_ERRORS: tuple[type[Exception], ...] = (*_VERIFY_ERRORS, AuditError)
DEFAULT_LOCK = Path("data/manifests/verifier-threshold-v1.json")


def _audit_source(
    matrix: str, lock: Path, matrix_path: Path, runs_dir: Path, manifest_dir: Path,
    gold_dir: Path, contexts_dir: Path, export: str, annotation_dir: Path,
) -> AuditSourceT:  # fmt: skip
    return load_audit_source(
        matrix=matrix, lock=lock, matrix_path=matrix_path, runs_dir=runs_dir,
        manifest_dir=manifest_dir, gold_dir=gold_dir, contexts_dir=contexts_dir, export=export,
        tag_exists=git_tag_exists, annotation_dir=annotation_dir,
        cfgs=load_models(DEFAULT_MODELS_PATH),
    )  # fmt: skip


@audit_app.command("sample")
def audit_sample(
    matrix: Annotated[str, typer.Option(help="The test T4 matrix.")] = "test-t4",
    n: Annotated[int, typer.Option(help="Plans to audit.")] = AUDIT_N,
    double: Annotated[int, typer.Option(help="Plans rater 2 also labels.")] = AUDIT_DOUBLE,
    seed: Annotated[int, typer.Option(help="Draw seed.")] = AUDIT_SEED,
    threshold_lock: Annotated[Path, typer.Option(help="Locked verifier threshold.")] = DEFAULT_LOCK,
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache (never committed).")] = Path("runs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    annotation_dir: Annotated[Path, typer.Option(help="Audit files.")] = Path("annotation"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts.")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Draw and freeze the audit (C2 and the threshold lock first). The key stays git-ignored."""
    try:
        src = _audit_source(matrix, threshold_lock, matrix_path, runs_dir, manifest_dir,
                            gold_dir, contexts_dir, export, annotation_dir)  # fmt: skip
        man = run_audit_sample(
            src, n=n, double=double, seed=seed, manifest_dir=manifest_dir,
            annotation_dir=annotation_dir,
        )  # fmt: skip
    except _AUDIT_ERRORS as exc:
        _fail(exc, "audit sample")
    typer.echo(f"froze audit {man.version}: {man.n} plans, {man.n_double} double-rated")


def _audit_world(
    rater_dir: Path, manifest_dir: Path, threshold_lock: Path, matrix_path: Path, runs_dir: Path,
    gold_dir: Path, contexts_dir: Path, export: str,
) -> tuple[AuditManifestT, AuditKeyT, AuditSourceT]:  # fmt: skip
    man = load_audit_manifest(audit_manifest_path(manifest_dir))
    key = load_audit_key(audit_key_path(rater_dir), man)
    require_same_audit_lock(man, threshold_lock)
    src = _audit_source(man.matrix, threshold_lock, matrix_path, runs_dir, manifest_dir,
                        gold_dir, contexts_dir, export, rater_dir)  # fmt: skip
    return man, key, src


@audit_app.command("export")
def audit_export(
    rater: Annotated[str, typer.Option(help="R1 or R2.")],
    threshold_lock: Annotated[Path, typer.Option(help="Locked verifier threshold.")] = DEFAULT_LOCK,
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache (never committed).")] = Path("runs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    annotation_dir: Annotated[Path, typer.Option(help="Audit files.")] = Path("annotation"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts.")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store.")] = Path("data/corpus"),
    retrieval_config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Write the rater's git-ignored packet and the blank text-free sheets."""
    try:
        man, key, src = _audit_world(annotation_dir, manifest_dir, threshold_lock, matrix_path,
                                     runs_dir, gold_dir, contexts_dir, export)  # fmt: skip
        rcfg, _ = load_retrieval_config(retrieval_config)
        store = ChunkStore.load(corpus_dir, manifest_dir, str(src.m.corpus), rcfg.pit)
        pkt, count = run_audit_export(man, key, src, store, rater, annotation_dir=annotation_dir)
    except _AUDIT_ERRORS as exc:
        _fail(exc, "audit export")
    typer.echo(f"wrote {pkt} (git-ignored) and the sheets: {count} plans")


@audit_app.command("import")
def audit_import(
    rater: Annotated[str, typer.Option(help="R1 or R2.")],
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    annotation_dir: Annotated[Path, typer.Option(help="Audit files.")] = Path("annotation"),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Validate a rater's sheets: complete, valid values, R2 exactly the double list (C2-gated)."""
    try:
        man = load_audit_manifest(audit_manifest_path(manifest_dir))
        require_audit_c2(man, matrix_path, manifest_dir, gold_dir, export, git_tag_exists)
        key = load_audit_key(audit_key_path(annotation_dir), man)
        counts = run_audit_import(man, key, rater, annotation_dir)
    except _AUDIT_ERRORS as exc:
        _fail(exc, "audit import")
    typer.echo(f"{rater} sheets valid: {counts}")


@audit_app.command("report")
def audit_report(
    out: Annotated[Path, typer.Option(help="Report (git-ignored runs/reports/).")] = Path(
        "runs/reports/audit-v1.md"
    ),
    threshold_lock: Annotated[Path, typer.Option(help="Locked verifier threshold.")] = DEFAULT_LOCK,
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache (never committed).")] = Path("runs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    annotation_dir: Annotated[Path, typer.Option(help="Audit files.")] = Path("annotation"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts.")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store.")] = Path("data/corpus"),
    retrieval_config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Unblind through the key and write the audit report (aggregates only)."""
    try:
        man, key, src = _audit_world(annotation_dir, manifest_dir, threshold_lock, matrix_path,
                                     runs_dir, gold_dir, contexts_dir, export)  # fmt: skip
        store: ChunkStore | None
        try:
            rcfg, _ = load_retrieval_config(retrieval_config)
            store = ChunkStore.load(corpus_dir, manifest_dir, str(src.m.corpus), rcfg.pit)
        except (FileNotFoundError, ValueError):
            store = None
        path = run_audit_report(
            man, key, src, store, annotation_dir=annotation_dir, runs_dir=runs_dir,
            n_resamples=N_RESAMPLES, out_path=out,
        )  # fmt: skip
    except _AUDIT_ERRORS as exc:
        _fail(exc, "audit report")
    typer.echo(f"wrote {path}")


codebook_app = typer.Typer(no_args_is_help=True, help="Annotation codebook checks.")
app.add_typer(codebook_app, name="codebook")


@codebook_app.command("check")
def codebook_check(
    root: Annotated[Path, typer.Option(help="Repository root.")] = Path(),
) -> None:
    """Exit non-zero if a quoted codebook block drifts from D-015 or the model prompts."""
    try:
        errors = check_codebook(root)
    except (CodebookError, FileNotFoundError) as exc:
        _fail(exc, "codebook check")
    if errors:
        for line in errors:
            typer.echo(line, err=True)
        raise typer.Exit(code=1)
    typer.echo("codebook matches its sources")


InterimDir = Annotated[Path, typer.Option(help="Canonical letter text (never committed).")]
annotate_app = typer.Typer(no_args_is_help=True, help="Gold-set tooling for Label Studio.")
app.add_typer(annotate_app, name="annotate")


@annotate_app.command("export-tasks")
def annotate_export_tasks(
    letters: Annotated[
        list[str] | None,
        typer.Option("--letters", help="Letter id; repeat the option or comma-separate."),
    ] = None,
    split: Annotated[
        str | None,
        typer.Option(
            help="dev or test (the split from `gold split`); sample (the test letters Ruthvik "
            "annotates, from `gold sample`), double (the sample subset both annotators label) or "
            "check (D-024: the silver check sample; needs --assisted-from)."
        ),
    ] = None,
    assisted_from: Annotated[
        Path | None,
        typer.Option(
            help="With --split check: the assisted tasks JSON (assist-merge output) to filter; "
            "--out must then be git-ignored and under annotation/assist/."
        ),
    ] = None,
    out: Annotated[Path, typer.Option(help="Tasks JSON (git-ignored by default).")] = DEFAULT_OUT,
    headings: Annotated[
        bool, typer.Option("--headings", help="Also propose unnumbered discipline sections.")
    ] = False,
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text.")] = Path(
        "data/interim"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Write Label Studio tasks: letter text plus rule-based predictions (never annotations)."""
    ids = [i for arg in letters or [] for i in arg.split(",") if i]
    if (split == "check") != (assisted_from is not None):
        typer.echo("annotate export-tasks: --split check and --assisted-from go together", err=True)
        raise typer.Exit(code=1)
    if split == "check" and assisted_from is not None:
        if ids:
            typer.echo("annotate export-tasks: pass --split or --letters, not both", err=True)
            raise typer.Exit(code=1)
        try:
            _require_assist_out(out, assisted_from)
            require_ignored_output(out, git_ignored)
            subset = subset_tasks(
                load_tasks(assisted_from), load_check(manifest_dir, export)["letter_ids"]
            )
            atomic_write_text(out, json.dumps(subset, ensure_ascii=False, indent=1) + "\n")
        except (
            SilverError,
            AssistError,
            UnignoredOutputError,
            FileNotFoundError,
            ValueError,
        ) as exc:
            _fail(exc, "annotate export-tasks")
        typer.echo(f"wrote {len(subset)} assisted check tasks to {out}")
        return
    if split is not None:
        if ids:
            typer.echo("annotate export-tasks: pass --split or --letters, not both", err=True)
            raise typer.Exit(code=1)
        try:
            ids = split_letter_ids(manifest_dir, export, split)
        except (SplitError, FileNotFoundError) as exc:
            _fail(exc, "annotate export-tasks")
    try:
        n = export_tasks(
            ids,
            out,
            manifest_dir=manifest_dir,
            interim_dir=interim_dir,
            export=export,
            headings=headings,
        )
    except (TaskExportError, FileNotFoundError, SnapshotError) as exc:
        _fail(exc, "annotate export-tasks")
    typer.echo(f"wrote {n} tasks to {out}")


def _guard_gold_overwrite(out: Path, alias: str, force: bool) -> None:
    """Refuse to replace an existing gold file: another annotator's never, the same one's only
    with ``--force``. An unreadable file counts as foreign (its owner cannot be established)."""
    if not out.exists():
        return
    try:
        owners = {json.loads(x)["annotator"] for x in out.read_text("utf-8").splitlines() if x}
    except (OSError, ValueError, KeyError, TypeError):
        raise FileExistsError(
            f"{out} exists and its annotator cannot be read; move it aside, nothing was written"
        ) from None
    if owners - {alias}:
        raise FileExistsError(
            f"{out} holds gold from annotator {', '.join(sorted(owners - {alias}))}, not {alias}; "
            "refusing to overwrite (even with --force), nothing was written"
        )
    if not force:
        raise FileExistsError(f"{out} already exists; pass --force to replace it")


@annotate_app.command("import")
def annotate_import(
    export_json: Annotated[Path, typer.Argument(help="Label Studio JSON export.")],
    annotator_alias: Annotated[str, typer.Option(help="A1 or A2.")],
    out: Annotated[Path, typer.Option(help="Gold letters JSONL.")],
    catalog_dir: CatalogDir = Path("data/catalogs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text.")] = Path(
        "data/interim"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Overwrite an existing --out of the same annotator (never another's)."
        ),
    ] = False,
) -> None:
    """Validate a Label Studio export against the codebook and write typed gold letters."""
    if annotator_alias not in ("A1", "A2"):
        typer.echo("annotate import: --annotator-alias must be A1 or A2", err=True)
        raise typer.Exit(code=1)
    alias: Literal["A1", "A2"] = "A1" if annotator_alias == "A1" else "A2"
    try:
        data = json.loads(export_json.read_text("utf-8"))
        canonical = load_canonical(manifest_dir, interim_dir, export, letter_ids_in(data))
        catalogs = load_catalogs(manifest_dir, catalog_dir)
        gold, skipped = import_export(
            data,
            canonical,
            alias,
            lambda text, on: resolve_text(text, on, catalogs),
            load_silver_refs(manifest_dir, export),
            load_guidance_titles(manifest_dir),
        )
    except (
        AnnotationImportError,
        TaskExportError,
        CatalogsMissingError,
        SnapshotError,
        FileNotFoundError,
        ValueError,  # includes json.JSONDecodeError and pydantic ValidationError
        UnicodeDecodeError,
    ) as exc:
        _fail(exc, "annotate import")
    try:
        _guard_gold_overwrite(out, alias, force)
    except FileExistsError as exc:
        _fail(exc, "annotate import")
    write_jsonl(out, gold)
    typer.echo(f"wrote {len(gold)} gold letters to {out} ({skipped} tasks without annotation)")


ASSIST_DIR = Path("annotation/assist")


def _require_assist_out(out: Path, tasks: Path) -> None:
    """Assisted tasks go only under annotation/assist/, never over another task file (D-023)."""
    if out.resolve() == tasks.resolve():
        raise AssistError(f"--out must not be --tasks ({tasks})")
    if not out.resolve().is_relative_to(ASSIST_DIR.resolve()):
        raise AssistError(f"--out must be under {ASSIST_DIR} (D-023: keep assisted tasks apart)")


@annotate_app.command("assist-merge")
def annotate_assist_merge(
    tasks: Annotated[Path, typer.Option(help="Rule-based tasks JSON (annotate export-tasks).")],
    suggestions: Annotated[Path, typer.Option(help="Claude suggestions JSONL (git-ignored).")],
    out: Annotated[
        Path,
        typer.Option(help="Assisted tasks JSON; must be git-ignored, under annotation/assist/."),
    ],
) -> None:
    """D-023: write tasks whose predictions are Claude's suggestions (A1 only, never A2)."""
    try:
        _require_assist_out(out, tasks)
        require_ignored_output(out, git_ignored)
        merged, rep = assist_merge(load_tasks(tasks), load_suggestions(suggestions))
        atomic_write_text(out, json.dumps(merged, ensure_ascii=False, indent=1) + "\n")
    except (AssistError, UnignoredOutputError, FileNotFoundError, ValueError, KeyError) as exc:
        _fail(exc, "annotate assist-merge")
    typer.echo(f"wrote {len(merged)} tasks to {out}: {len(rep.assisted)} assisted")
    for d in rep.dropped:
        typer.echo(f"dropped suggestion: letter {d.letter_id} #{d.index}: {d.reason}")
    for d in rep.warnings:
        typer.echo(f"warning: letter {d.letter_id} #{d.index}: {d.reason}")
    if rep.rule_based:
        typer.echo("rule-based predictions kept for: " + ", ".join(rep.rule_based))
    if rep.unknown:
        typer.echo("suggestions for letters not in the tasks: " + ", ".join(rep.unknown))


@annotate_app.command("assist-stats")
def annotate_assist_stats(
    export_json: Annotated[Path, typer.Option("--export", help="A1's Label Studio JSON export.")],
    suggestions: Annotated[Path, typer.Option(help="Claude suggestions JSONL.")],
    tasks: Annotated[Path, typer.Option(help="The assisted tasks JSON (assist-merge output).")],
    gold: Annotated[
        Path | None, typer.Option(help="A1's `annotate import` output (adds origin counts).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Text-free report.")] = Path(
        "reports/annotation-assist-v1.md"
    ),
) -> None:
    """D-023: text-free counts of how A1 accepted, edited or deleted Claude's suggestions."""
    try:
        gold_by_id = (
            {
                g.letter_id: g
                for g in map(GoldLetter.model_validate_json, gold.read_text("utf-8").splitlines())
                if g
            }
            if gold
            else None
        )
        stats = compute_stats(
            json.loads(export_json.read_text("utf-8")),
            load_tasks(tasks),
            load_suggestions(suggestions),
            gold_by_id,
        )
    except (AssistError, FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        _fail(exc, "annotate assist-stats")
    atomic_write_text(out, render_stats(stats))
    typer.echo(f"wrote {out} ({len(stats.per_letter)} letters)")


@annotate_app.command("assist-silver")
def annotate_assist_silver(
    tasks: Annotated[Path, typer.Option(help="The assisted tasks JSON (assist-merge output).")],
    out: Annotated[Path, typer.Option(help="Silver letters JSONL; must be git-ignored.")],
    catalog_dir: CatalogDir = Path("data/catalogs"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text.")] = Path(
        "data/interim"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
    force: Annotated[bool, typer.Option("--force", help="Replace an existing --out.")] = False,
    alias: Annotated[
        str,
        typer.Option(
            help="Annotator alias: SILVER (final labels) or AI1/AI2 (blind AI re-annotators of "
            "the check letters; D-024 amendment)."
        ),
    ] = "SILVER",
) -> None:
    """D-024: the shown claude-assist-v1 suggestions as SILVER letters (AI labels, not gold).

    Spans are validated against the canonical letters as `annotate import` does and references
    are resolved the same way; every reference gets origin `ai_suggested` (no annotator accepted,
    edited or added it)."""
    try:
        if alias not in ("SILVER", "AI1", "AI2"):
            raise SilverError("--alias must be SILVER, AI1 or AI2")
        require_ignored_output(out, git_ignored)
        if out.exists() and not force:
            raise SilverError(f"{out} already exists; pass --force to replace it")
        data = load_tasks(tasks)
        canonical = load_canonical(
            manifest_dir, interim_dir, export, {str(t["data"]["letter_id"]) for t in data}
        )
        catalogs = load_catalogs(manifest_dir, catalog_dir)
        silver_letters, rep = build_silver(
            data,
            canonical,
            lambda text, on: resolve_text(text, on, catalogs),
            cast("SilverAlias", alias),
        )
    except (
        SilverError,
        AssistError,
        UnignoredOutputError,
        TaskExportError,
        CatalogsMissingError,
        SnapshotError,
        FileNotFoundError,
        KeyError,
        ValueError,
    ) as exc:
        _fail(exc, "annotate assist-silver")
    write_jsonl(out, silver_letters)
    typer.echo(
        f"wrote {rep.letters} silver letters to {out}: {rep.deficiencies} deficiencies, "
        f"{rep.requests} requests, {rep.references} references; abstained: {len(rep.abstained)}"
    )
    if rep.unassisted:
        typer.echo(
            "no silver label (no claude-assist-v1 suggestions): " + ", ".join(rep.unassisted),
            err=True,
        )


@annotate_app.command("silver-sample")
def annotate_silver_sample(
    n: Annotated[int, typer.Option(help="Letters to check.")] = CHECK_N,
    seed: Annotated[int, typer.Option(help="Seed recorded in D-024.")] = CHECK_SEED,
    force: Annotated[
        bool, typer.Option("--force", help="Redraw over a different manifest.")
    ] = False,
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
    manifest_dir: ManifestDir = Path("data/manifests"),
) -> None:
    """D-024: draw the seeded sample of gold-sample letters both reviewers check (ids only)."""
    try:
        path, result = write_check(manifest_dir, export, n=n, seed=seed, force=force)
    except (SilverError, SplitError, FileNotFoundError, KeyError, ValueError) as exc:
        _fail(exc, "annotate silver-sample")
    typer.echo(f"wrote {path}: {result['n']} letters, seed {result['seed']}")
    for lid in result["letter_ids"]:
        typer.echo(f"  {lid}")


@annotate_app.command("silver-check")
def annotate_silver_check(
    silver: Annotated[Path, typer.Option(help="Silver letters (assist-silver output).")],
    check1: Annotated[
        Path,
        typer.Option(
            "--check1",
            "--a1",
            help="Check file 1: A1 (human, `annotate import`) or AI1 (blind AI, assist-silver).",
        ),
    ],
    check2: Annotated[
        Path,
        typer.Option(
            "--check2",
            "--a2",
            help="Check file 2: A2 (human, `annotate import`) or AI2 (blind AI, assist-silver).",
        ),
    ],
    out: Annotated[Path, typer.Option(help="Text-free report.")] = Path("reports/silver-check.md"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """D-024: measure the silver labels against the two check files (aggregates and ids only).

    A1/A2 files are non-expert human reviewers; AI1/AI2 files are blind AI re-annotators
    (D-024 amendment) and are measured as AI-to-AI agreement, never called human."""
    try:

        def load(path: Path) -> list[GoldLetter]:
            return [
                GoldLetter.model_validate_json(x) for x in path.read_text("utf-8").splitlines() if x
            ]

        ids = load_check(manifest_dir, export)["letter_ids"]
        manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
        family_of = {
            r.letter_id: r.family_id
            for r in (
                LetterRecord.model_validate_json(x)
                for x in manifest.read_text("utf-8").splitlines()
            )
        }
        rows1, rows2 = load(check1), load(check2)
        names = check_aliases(rows1, rows2)
        text = check_report(
            load(silver),
            rows1,
            rows2,
            check_ids=ids,
            family_of=family_of,
            shas={
                "silver": file_sha256(silver),
                f"{names[0]} check": file_sha256(check1),
                f"{names[1]} check": file_sha256(check2),
            },
        )
    except (SilverError, FileNotFoundError, ValueError, UnicodeDecodeError) as exc:
        _fail(exc, "annotate silver-check")
    atomic_write_text(out, text)
    typer.echo(f"wrote {out} ({len(ids)} check letters)")


@annotate_app.command("silver-review-report")
def annotate_silver_review_report(
    log: Annotated[
        Path,
        typer.Option(help="Adjudicator decisions JSONL: {letter_id, def, action, rule, decision}."),
    ],
    out: Annotated[Path, typer.Option(help="Text-free report.")] = Path(
        "reports/silver-review-log.md"
    ),
    sample_manifest: Annotated[
        Path, typer.Option(help="Gold-sample manifest: every log letter id must be in it.")
    ] = Path("data/manifests/gold-sample-2026-10-05.json"),
) -> None:
    """D-024 amendment: text-free counts of the multi-agent review proposals and decisions."""
    try:
        text = report_from_file(log, sample_manifest)
    except (SilverError, FileNotFoundError, ValueError, KeyError, UnicodeDecodeError) as exc:
        _fail(exc, "annotate silver-review-report")
    atomic_write_text(out, text)
    typer.echo(f"wrote {out}")


gold_app = typer.Typer(no_args_is_help=True, help="Dev/test split and the gold freeze.")
app.add_typer(gold_app, name="gold")


def _bytes_or_none(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() else None


@gold_app.command("split")
def gold_split(
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
    seed: Annotated[int, typer.Option(help="Shuffle seed.")] = SPLIT_DEFAULT_SEED,
    test_frac: Annotated[
        float, typer.Option(help="Fraction of families per stratum to test.")
    ] = 0.5,
    force: Annotated[
        bool, typer.Option("--force", help="Replace a different existing split (deliberate).")
    ] = False,
    manifest_dir: ManifestDir = Path("data/manifests"),
) -> None:
    """Split included usable letters into dev/test by family (stratified, seeded)."""
    before = _bytes_or_none(split_path(manifest_dir, export))
    try:
        path, result = write_split(
            manifest_dir, export, seed=seed, test_frac=test_frac, force=force
        )
    except (SplitError, FileNotFoundError, ValueError) as exc:
        _fail(exc, "gold split")
    c = result["counts"]
    verb = "unchanged" if path.read_bytes() == before else "wrote"
    typer.echo(f"{verb} {path}: {c['dev_letters']} dev and {c['test_letters']} test letters")
    for key, row in result["strata"].items():
        typer.echo(f"  {key}: {row}")


@gold_app.command("sample")
def gold_sample(
    letters: Annotated[
        int, typer.Option(help="Target sample size in letters (family-whole).")
    ] = 80,
    double_frac: Annotated[
        float, typer.Option(help="Fraction of the SAMPLE per stratum for double annotation.")
    ] = 0.2,
    seed: Annotated[int, typer.Option(help="Shuffle seed.")] = SPLIT_DEFAULT_SEED,
    extend_to: Annotated[
        int | None, typer.Option(help="Append families up to N letters; never redraws.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-draw over an existing sample (deliberate).")
    ] = False,
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text.")] = Path(
        "data/interim"
    ),
) -> None:
    """Draw the gold sample (family-whole, stratified) and its double-annotation list."""
    before = _bytes_or_none(sample_path(manifest_dir, export))
    try:
        path, result = write_sample(
            manifest_dir,
            interim_dir,
            export,
            letters=letters,
            double_frac=double_frac,
            seed=seed,
            extend_to=extend_to,
            force=force,
        )
    except (SplitError, TaskExportError, SnapshotError, FileNotFoundError, ValueError) as exc:
        _fail(exc, "gold sample")
    c = result["counts"]
    verb = "unchanged" if path.read_bytes() == before else "wrote"
    typer.echo(
        f"{verb} {path}: {c['sample_letters']} letters in {c['sample_families']} families, "
        f"{c['double_annotate']} double, {c['presegment_proposals']} presegmenter proposals"
    )
    for key, row in result["strata"].items():
        typer.echo(f"  {key}: {row}")


@gold_app.command("freeze")
def gold_freeze(
    version: Annotated[str, typer.Option(help="Gold version, e.g. v1.")],
    a1: Annotated[Path | None, typer.Option(help="A1's gold letters (pre-adjudication).")] = None,
    adjudicated: Annotated[
        Path | None, typer.Option(help="Adjudicated final gold letters.")
    ] = None,
    silver: Annotated[
        Path | None,
        typer.Option(help="D-024 silver mode: the AI-assisted silver letters (assist-silver)."),
    ] = None,
    check_a1: Annotated[
        Path | None, typer.Option(help="Silver mode: check file 1 (A1 human or AI1 blind AI).")
    ] = None,
    check_a2: Annotated[
        Path | None, typer.Option(help="Silver mode: check file 2 (A2 human or AI2 blind AI).")
    ] = None,
    check_report_path: Annotated[
        Path, typer.Option("--check-report", help="Silver mode: `annotate silver-check` output.")
    ] = Path("reports/silver-check.md"),
    out: Annotated[Path, typer.Option(help="Gold directory.")] = Path("data/gold"),
    a2: Annotated[Path | None, typer.Option(help="A2's gold letters (pre-adjudication).")] = None,
    dev_gold: Annotated[
        Path | None, typer.Option(help="Dev-split gold letters (no adjudication needed).")
    ] = None,
    adjudication_log: Annotated[Path, typer.Option(help="Adjudication log CSV.")] = Path(
        "annotation/adjudication-log.csv"
    ),
    codebook: Annotated[Path, typer.Option(help="Codebook markdown.")] = Path(
        "protocols/annotation.md"
    ),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: Annotated[Path, typer.Option(help="Canonical letter text.")] = Path(
        "data/interim"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Validate and freeze the gold set. Refuses on any gap; never tags (prints the command).

    Human mode: --a1, --adjudicated (and --a2). Silver mode (D-024): --silver, --check-a1 and
    --check-a2 instead; the labels are then AI-assisted silver, not expert gold."""
    try:
        if silver is not None:
            if any(x is not None for x in (a1, a2, adjudicated)):
                raise FreezeError("--silver excludes --a1, --a2 and --adjudicated")
            if check_a1 is None or check_a2 is None:
                raise FreezeError("silver mode needs --check-a1 and --check-a2")
            meta = freeze_silver(
                silver=silver,
                check_a1=check_a1,
                check_a2=check_a2,
                check_report=check_report_path,
                version=version,
                out_dir=out,
                manifest_dir=manifest_dir,
                interim_dir=interim_dir,
                export=export,
                codebook=codebook,
                dev_gold=dev_gold,
            )
        else:
            if a1 is None or adjudicated is None:
                raise FreezeError("give --a1 and --adjudicated, or --silver with the check files")
            if check_a1 is not None or check_a2 is not None:
                raise FreezeError("--check-a1 and --check-a2 belong to --silver mode")
            meta = freeze(
                a1=a1,
                a2=a2,
                adjudicated=adjudicated,
                version=version,
                out_dir=out,
                manifest_dir=manifest_dir,
                interim_dir=interim_dir,
                export=export,
                adjudication_log=adjudication_log,
                codebook=codebook,
                dev_gold=dev_gold,
            )
    except (
        FreezeError,
        SplitError,
        TaskExportError,
        SnapshotError,
        FileNotFoundError,
        ValueError,  # includes json.JSONDecodeError, UnicodeDecodeError and pydantic errors
    ) as exc:
        _fail(exc, "gold freeze")
    c = meta["counts"]
    files = f"{out}/{version}/gold-{version}-test.jsonl"
    if c["dev_gold_letters"]:
        files += f" and {out}/{version}/gold-{version}-dev.jsonl"
    kind = {
        "ai_only_silver": "AI-only silver (D-024 amendment)",
        "ai_assisted_silver": "AI-assisted silver (D-024)",
    }.get(meta.get("label_source", ""), "gold")
    typer.echo(
        f"froze {c['test_gold_letters']} test and {c['dev_gold_letters']} dev {kind} letters as "
        f"{files}"
    )
    typer.echo(f"commit (git add -f {out}/{version}) and then run: git tag gold-{version}")


class AgreementRound(StrEnum):
    PILOT = "pilot"
    MAIN = "main"


@annotate_app.command("agreement")
def annotate_agreement(
    a1: Annotated[Path, typer.Argument(help="A1's gold letters JSONL (pre-adjudication).")],
    a2: Annotated[Path, typer.Argument(help="A2's gold letters JSONL (pre-adjudication).")],
    out: Annotated[Path, typer.Option(help="Report, e.g. reports/agreement-pilot.md.")],
    round_: Annotated[
        AgreementRound,
        typer.Option("--round", help="pilot: M1 (kappa >= 0.5) applies; main: M2 (>= 0.6)."),
    ],
    disagreements_out: Annotated[
        Path | None,
        typer.Option(
            help="Per-item list (default annotation/adjudication/<tag>-disagreements.md)."
        ),
    ] = None,
    manifest_dir: ManifestDir = Path("data/manifests"),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Inter-annotator agreement report (aggregates and ids only; deterministic)."""
    try:
        gold1 = [GoldLetter.model_validate_json(x) for x in a1.read_text("utf-8").splitlines() if x]
        gold2 = [GoldLetter.model_validate_json(x) for x in a2.read_text("utf-8").splitlines() if x]
        manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
        family_of = {
            r.letter_id: r.family_id
            for r in (
                LetterRecord.model_validate_json(x)
                for x in manifest.read_text("utf-8").splitlines()
            )
        }
        result = compute_agreement(gold1, gold2, family_of)
    except (AgreementError, FileNotFoundError, ValueError, UnicodeDecodeError) as exc:
        _fail(exc, "annotate agreement")
    report = render_agreement_report(
        result,
        round_name=round_.value,
        sha_a1=file_sha256(a1),
        sha_a2=file_sha256(a2),
        tag=out.stem.removeprefix("agreement-"),
    )
    tag = out.stem.removeprefix("agreement-")
    dis_path = disagreements_out or Path("annotation/adjudication") / f"{tag}-disagreements.md"
    atomic_write_text(out, report)
    atomic_write_text(dis_path, render_disagreements(result, tag))
    k = result.classification.kappa.kappa
    for name, bar in (("M1", M1_THRESHOLD), ("M2", M2_THRESHOLD)):
        status = milestone(k, bar)
        applies = (name == "M1") == (round_ is AgreementRound.PILOT)
        typer.echo(
            f"{name} (kappa >= {bar}): {status} \u2014 {kappa_summary(result)}"
            + (" [applies to this round]" if applies else "")
        )
    typer.echo(f"wrote {out} and {dis_path}")


class GoldSplit(StrEnum):
    TEST = "test"
    DEV = "dev"


score_app = typer.Typer(
    no_args_is_help=False,
    help="Score model runs against gold (default), or `score baseline` for the baselines.",
)
app.add_typer(score_app, name="score")


@score_app.callback(invoke_without_command=True)
def score_command(
    ctx: typer.Context,
    split: Annotated[
        GoldSplit | None, typer.Option(help="test (headline) or dev (not a headline).")
    ] = None,
    model: Annotated[str | None, typer.Option(help="Alias in configs/models.yaml.")] = None,
    out: Annotated[Path | None, typer.Option(help="Report, e.g. reports/score-<tag>.md.")] = None,
    gold: Annotated[str | None, typer.Option(help="Frozen gold version, e.g. v1.")] = None,
    dev_gold: Annotated[
        Path | None,
        typer.Option(help="An `annotate import` dev gold file (--split dev only; unfrozen)."),
    ] = None,
    model_version: Annotated[
        str | None, typer.Option(help="Pinned version; default: the one in the cache.")
    ] = None,
    condition: Annotated[Condition, typer.Option(help="Run condition to score.")] = (
        Condition.CLOSED_BOOK
    ),
    contexts: Annotated[
        Path | None,
        typer.Option(help="Frozen #g bundles file for --condition retrieval|oracle."),
    ] = None,
    verify_contexts: Annotated[
        bool,
        typer.Option(
            "--verify-contexts", help="Rebuild every bundle's input hash from the corpus."
        ),
    ] = False,
    t1_prompt: Annotated[str, typer.Option(help="T1 prompt (prompts/<name>.md).")] = T1_PROMPT,
    t23_prompt: Annotated[
        str | None, typer.Option(help="T2+T3 prompt (default: by condition).")
    ] = None,
    trials: Annotated[
        int | None, typer.Option(help="Expected trials per item (default: the most seen).")
    ] = None,
    headline: Annotated[
        bool | None, typer.Option(help="Label as a headline result; refused for the dev split.")
    ] = None,
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    interim_dir: InterimDir = Path("data/interim"),
    catalog_dir: CatalogDir = Path("data/catalogs"),
    runs_dir: Annotated[Path, typer.Option(help="Cache and ledger (never committed).")] = Path(
        "runs"
    ),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (--verify-contexts).")] = Path(
        "data/corpus"
    ),
    retrieval_config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Score a model's cached runs against gold (aggregates only; deterministic).

    Gold is a frozen version (`--gold`) or, for `--split dev`, an unfrozen dev file
    (`--dev-gold`). A test score needs the frozen gold and its git tag. `--condition retrieval` or
    `oracle` needs `--contexts` (the frozen #g bundles); T1 is always scored closed-book.
    """
    if ctx.invoked_subcommand is not None:
        return
    try:
        if split is None or model is None or out is None:
            raise ScoreError("--split, --model and --out are required")
        if split is GoldSplit.TEST:  # C2: the repo's own frozen gold, no redirected copy
            require_default_split_inputs(
                "test", "test scoring", manifest_dir=manifest_dir, gold_dir=gold_dir, export=export
            )
        report = run_score(
            gold_version=gold,
            dev_gold=dev_gold,
            contexts=contexts,
            verify_contexts=verify_contexts,
            corpus_dir=corpus_dir,
            retrieval_config=retrieval_config,
            tag_exists=git_tag_exists,
            split=split.value,
            model=model,
            model_version=model_version,
            condition=condition,
            t1_prompt=t1_prompt,
            t23_prompt=t23_prompt,
            trials=trials,
            headline=headline,
            gold_dir=gold_dir,
            manifest_dir=manifest_dir,
            interim_dir=interim_dir,
            catalog_dir=catalog_dir,
            runs_dir=runs_dir,
            export=export,
        )
    except _CLI_ERRORS as exc:
        _fail(exc, "score")
    _write_out(out, report, "score", test=split is GoldSplit.TEST)


@score_app.command("remediation")
def score_remediation(
    matrix: Annotated[str, typer.Option(help="T4 matrix name in configs/runs.yaml.")],
    model: Annotated[str, typer.Option(help="Alias in configs/models.yaml.")],
    threshold_lock: Annotated[
        Path | None, typer.Option(help="Locked verifier threshold (needed for test).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Report (default: reports/ for dev, runs/reports/ test).")
    ] = None,
    model_version: Annotated[
        str | None, typer.Option(help="Pinned version; default: the one in the cache.")
    ] = None,
    matrix_path: Annotated[Path, typer.Option(help="Run matrices.")] = Path("configs/runs.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Cache and ledger (never committed).")] = Path(
        "runs"
    ),
    manifest_dir: ManifestDir = Path("data/manifests"),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts (C1).")] = Path(
        "data/contexts"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    retrieval_config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    annotation_dir: Annotated[Path, typer.Option(help="Label sheets.")] = Path("annotation"),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = "2026-10-05",
) -> None:
    """Score T4 remediation plans without gold plans (aggregates only; deterministic).

    Reads the run cache, the frozen contexts and the verifier cache; never calls a model or a
    verifier. Without verifier scores the verifier metrics read NOT EVALUATED.
    """
    try:
        text, default, split = run_score_remediation(
            matrix=matrix, model=model, lock=threshold_lock, matrix_path=matrix_path,
            runs_dir=runs_dir, manifest_dir=manifest_dir, gold_dir=gold_dir,
            contexts_dir=contexts_dir, corpus_dir=corpus_dir, retrieval_config=retrieval_config,
            export=export, tag_exists=git_tag_exists, model_version=model_version,
            annotation_dir=annotation_dir, cfgs=load_models(DEFAULT_MODELS_PATH),
        )  # fmt: skip
        target = out or default
        write_t4_report(text, target, split)
    except _VERIFY_ERRORS as exc:
        _fail(exc, "score remediation")
    typer.echo(f"wrote {target}")


@score_app.command("baseline")
def score_baseline(
    split: Annotated[GoldSplit, typer.Option(help="test (C2-gated) or dev.")],
    out: Annotated[Path, typer.Option(help="Report, e.g. reports/baselines-v1-dev.md.")],
    gold: Annotated[str | None, typer.Option(help="Frozen gold version, e.g. v1.")] = None,
    dev_gold: Annotated[
        Path | None, typer.Option(help="An `annotate import` dev gold file (--split dev only).")
    ] = None,
    corpus: Annotated[str, typer.Option(help="Corpus version label.")] = "v1",
    retrievers: Annotated[str, typer.Option(help="Comma list of bm25, dense, hybrid.")] = (
        "bm25,dense,hybrid"
    ),
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    corpus_dir: Annotated[Path, typer.Option(help="Local text store (never committed).")] = Path(
        "data/corpus"
    ),
    indexes_dir: Annotated[Path, typer.Option(help="Embeddings (never committed).")] = Path(
        "data/indexes"
    ),
    config: Annotated[Path, typer.Option(help="Retrieval config.")] = Path(
        "configs/retrieval.yaml"
    ),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = DEFAULT_EXPORT,
    device: Annotated[str, typer.Option(help="auto, cpu, mps or cuda.")] = "auto",
) -> None:
    """T3 keyword/embedding baselines (Hit@k, <= 3 documents each) and the T2 majority class.

    Dense and hybrid are skipped, with the reason, when the [dense] extra or the embeddings are
    missing. The test split needs the frozen gold and its tag (C2).
    """
    try:
        if split is GoldSplit.TEST:
            require_default_split_inputs(
                "test", "test baselines", manifest_dir=manifest_dir, gold_dir=gold_dir,
                export=export,
            )  # fmt: skip
        report = run_baselines(
            gold_version=gold, dev_gold=dev_gold, split=split.value, corpus=corpus,
            retrievers=[n.strip() for n in retrievers.split(",") if n.strip()],
            gold_dir=gold_dir, manifest_dir=manifest_dir, corpus_dir=corpus_dir,
            indexes_dir=indexes_dir, retrieval_config=config, export=export, device=device,
            tag_exists=git_tag_exists,
        )  # fmt: skip
    except _CLI_ERRORS as exc:
        _fail(exc, "score baseline")
    _write_out(out, report, "score baseline", test=split is GoldSplit.TEST)


@score_app.command("gold-free")
def score_gold_free(
    gold: Annotated[str, typer.Option(help="Frozen gold version (gates the command; test).")],
    model: Annotated[str, typer.Option(help="Alias in configs/models.yaml.")],
    out: Annotated[Path, typer.Option(help="Report, e.g. runs/reports/gold-free-<model>.md.")],
    condition: Annotated[Condition, typer.Option(help="closed_book or retrieval.")] = (
        Condition.CLOSED_BOOK
    ),
    corpus: Annotated[str | None, typer.Option(help="Corpus version (retrieval).")] = None,
    model_version: Annotated[
        str | None, typer.Option(help="Pinned version; default: the one in the cache.")
    ] = None,
    t1_prompt: Annotated[str, typer.Option(help="T1 prompt (prompts/<name>.md).")] = T1_PROMPT,
    t23_prompt: Annotated[
        str | None, typer.Option(help="T2+T3 prompt (default: by condition).")
    ] = None,
    trials: Annotated[
        int | None, typer.Option(help="Expected trials per item (default: the most seen).")
    ] = None,
    gold_dir: Annotated[Path, typer.Option(help="Frozen gold directory.")] = Path("data/gold"),
    manifest_dir: ManifestDir = Path("data/manifests"),
    catalog_dir: CatalogDir = Path("data/catalogs"),
    runs_dir: Annotated[Path, typer.Option(help="Cache and ledger (never committed).")] = Path(
        "runs"
    ),
    contexts_dir: Annotated[Path, typer.Option(help="Git-ignored contexts (C1).")] = Path(
        "data/contexts"
    ),
    interim_dir: InterimDir = Path("data/interim"),
    export: Annotated[str, typer.Option(help="Letters export date (YYYY-MM-DD).")] = DEFAULT_EXPORT,
    models_path: Annotated[Path, typer.Option(help="Model aliases.")] = Path("configs/models.yaml"),
) -> None:
    """Gold-free citation validity of a model's `#d` records on the unannotated test letters.

    No gold-dependent number is computed. C2-gated: the frozen gold and its tag must exist and the
    inputs stay at their defaults. A gold-sample letter among the records is a hard error.
    """
    try:
        require_default_split_inputs(
            "test", "gold-free scoring", manifest_dir=manifest_dir, gold_dir=gold_dir,
            export=export,
        )  # fmt: skip
        cfgs_all = load_models(models_path)
        report = run_gold_free(
            gold_version=gold, model=model, model_version=model_version, condition=condition,
            corpus=corpus, t1_prompt=t1_prompt, t23_prompt=t23_prompt, trials=trials,
            gold_dir=gold_dir, manifest_dir=manifest_dir, catalog_dir=catalog_dir,
            runs_dir=runs_dir, contexts_dir=contexts_dir, interim_dir=interim_dir,
            tag_exists=git_tag_exists, export=export,
            schemas=output_schemas(cfgs_all), cfgs=cfgs_all,
        )  # fmt: skip
    except _CLI_ERRORS as exc:
        _fail(exc, "score gold-free")
    _write_out(out, report, "score gold-free", test=True)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@schemas_app.command("export")
def schemas_export(directory: SchemaDir = Path("schemas")) -> None:
    """Regenerate JSON schemas from the Pydantic models."""
    for path in write_schemas(directory):
        typer.echo(f"wrote {path}")


@schemas_app.command("check")
def schemas_check(directory: SchemaDir = Path("schemas")) -> None:
    """Exit non-zero if committed schemas drift from the models."""
    stale = stale_schemas(directory)
    if stale:
        typer.echo(f"stale schemas: {', '.join(stale)}. Run `crl-bench schemas export`.", err=True)
        raise typer.Exit(code=1)
    typer.echo("schemas up to date")
