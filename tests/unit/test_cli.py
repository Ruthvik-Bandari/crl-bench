from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from crl_bench import __version__
from crl_bench.cli import app
from crl_bench.schema_export import stale_schemas

runner = CliRunner()
REPO_SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_committed_schemas_match_models() -> None:
    assert stale_schemas(REPO_SCHEMAS) == [], "run `uv run crl-bench schemas export`"


def test_schemas_check_detects_drift(tmp_path: Path) -> None:
    assert runner.invoke(app, ["schemas", "export", "--directory", str(tmp_path)]).exit_code == 0
    assert runner.invoke(app, ["schemas", "check", "--directory", str(tmp_path)]).exit_code == 0

    (tmp_path / "remediation_output.schema.json").write_text("{}\n", "utf-8")
    result = runner.invoke(app, ["schemas", "check", "--directory", str(tmp_path)])
    assert result.exit_code == 1
    assert "remediation_output" in result.stderr


def test_references_letters_reports_missing_catalogs(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "references",
            "letters",
            "--manifest-dir",
            str(tmp_path),
            "--catalog-dir",
            str(tmp_path),
            "--report-path",
            str(tmp_path / "r.md"),
        ],
    )
    assert result.exit_code == 1
    assert "catalog fda-guidance" in result.stderr  # names the command that makes the input
    assert "Traceback" not in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert not (tmp_path / "r.md").exists()


def test_export_tasks_split_help_names_every_split() -> None:
    from typer.testing import CliRunner

    from crl_bench.cli import app

    res = CliRunner().invoke(app, ["annotate", "export-tasks", "--help"], terminal_width=200)
    text = " ".join(res.output.split())
    for word in ("dev or test", "gold split", "sample", "gold sample", "double"):
        assert word in text
