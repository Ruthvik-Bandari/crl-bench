from __future__ import annotations

import csv
from pathlib import Path

from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.evaluation.pilot import (
    TEMPLATE_COLUMNS,
    TEMPLATE_ROWS_PER_LETTER,
    write_gold_template,
)


def test_template_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    write_gold_template(path, ["l1", "l2"])
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == TEMPLATE_COLUMNS
    assert len(rows) == 2 * TEMPLATE_ROWS_PER_LETTER
    assert all(r["quote"] == "" and r["summary"] == "" for r in rows)


def test_export_template_command(tmp_path: Path) -> None:
    manifests = tmp_path / "m"
    manifests.mkdir()
    (manifests / "pilot-selection-2026-10-05.json").write_text(
        '{"letter_ids": ["a", "b", "c", "d"], "strata": {"a": "approved/pdf", '
        '"b": "approved/openfda", "c": "unapproved/pdf", "d": "unapproved/pdf"}}',
        "utf-8",
    )
    out = tmp_path / "gold.csv"
    r = CliRunner().invoke(
        app, ["pilot", "export-template", "--manifest-dir", str(manifests), "--out", str(out)]
    )
    assert r.exit_code == 0, r.output
    with out.open(newline="") as fh:
        ids = {row["letter_id"] for row in csv.DictReader(fh)}
    assert len(ids) == 3
    assert {"b"} <= ids  # the approved/openfda letter is always included
    assert ids & {"c", "d"}


def test_export_template_missing_selection(tmp_path: Path) -> None:
    r = CliRunner().invoke(app, ["pilot", "export-template", "--manifest-dir", str(tmp_path)])
    assert r.exit_code == 1
    assert "crl-bench pilot" in r.stderr


def test_pilot_rejects_unknown_model() -> None:
    r = CliRunner().invoke(app, ["pilot", "--model", "no-such-model"])
    assert r.exit_code == 1
    assert "unknown model" in r.stderr
