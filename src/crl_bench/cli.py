"""Command-line entry point: ``crl-bench``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from crl_bench import __version__
from crl_bench.ingest.openfda import ingest_snapshot
from crl_bench.schema_export import stale_schemas, write_schemas

app = typer.Typer(no_args_is_help=True, add_completion=False)
schemas_app = typer.Typer(no_args_is_help=True, help="LLM output JSON schemas.")
ingest_app = typer.Typer(no_args_is_help=True, help="Download and record source data.")
app.add_typer(schemas_app, name="schemas")
app.add_typer(ingest_app, name="ingest")

SchemaDir = Annotated[Path, typer.Option(help="Directory holding the committed schemas.")]
RawDir = Annotated[Path, typer.Option(help="Where raw downloads go (never committed).")]
ManifestDir = Annotated[Path, typer.Option(help="Where committed manifests go.")]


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
