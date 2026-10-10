from __future__ import annotations

import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.evaluation.pilot import (
    TEMPLATE_COLUMNS,
    TEMPLATE_ROWS_PER_LETTER,
    load_gold_quotes,
    t1_recall,
    token_set_ratio,
    write_gold_template,
)

GOLD = [
    "The facility inspection identified significant objectionable conditions at the site.",
    "You did not provide adequate stability data to support the proposed shelf life.",
]


def test_recall_exact_and_whitespace_insensitive() -> None:
    pred = [GOLD[0].replace(" ", "  \n"), GOLD[1]]
    assert t1_recall(GOLD, pred) == 1.0


def test_recall_containment_counts() -> None:
    longer = "Deficiency 2. " + GOLD[1] + " Please submit the missing data."
    assert t1_recall([GOLD[1]], [longer]) == 1.0


def test_recall_partial_and_zero() -> None:
    assert t1_recall(GOLD, [GOLD[0]]) == 0.5
    assert t1_recall(GOLD, ["Unrelated text about labeling and carton artwork."]) == 0.0
    assert t1_recall(GOLD, []) == 0.0


def test_recall_threshold_edges() -> None:
    gold = "a b c d e f g h i j"
    assert token_set_ratio(gold, gold) == 1.0
    near = "a b c d e f g h x y"  # 8 of 10 tokens shared
    assert 0.79 < token_set_ratio(gold, near) < 0.95
    assert t1_recall([gold], [near]) == 1.0
    far = "a b c d e x y z w v"  # 5 of 10 shared
    assert token_set_ratio(gold, far) < 0.8
    assert t1_recall([gold], [far]) == 0.0
    assert t1_recall([gold], [gold + " k l m"]) == 1.0  # containment


def test_recall_needs_gold() -> None:
    with pytest.raises(ValueError, match="no gold"):
        t1_recall([], ["x"])


def test_template_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    write_gold_template(path, ["l1", "l2"])
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == TEMPLATE_COLUMNS
    assert len(rows) == 2 * TEMPLATE_ROWS_PER_LETTER
    assert all(r["quote"] == "" and r["summary"] == "" for r in rows)
    assert load_gold_quotes(path) == {}
    rows[0]["quote"] = "filled, with a comma"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TEMPLATE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert load_gold_quotes(path) == {"l1": ["filled, with a comma"]}


def test_export_template_command(tmp_path: Path) -> None:
    manifests = tmp_path / "m"
    manifests.mkdir()
    (manifests / "pilot-selection-2026-10-05.json").write_text(
        '{"letter_ids": ["a", "b", "c", "d"]}', "utf-8"
    )
    out = tmp_path / "gold.csv"
    r = CliRunner().invoke(
        app, ["pilot", "export-template", "--manifest-dir", str(manifests), "--out", str(out)]
    )
    assert r.exit_code == 0, r.output
    with out.open(newline="") as fh:
        assert {row["letter_id"] for row in csv.DictReader(fh)} == {"a", "b", "c"}


def test_export_template_missing_selection(tmp_path: Path) -> None:
    r = CliRunner().invoke(app, ["pilot", "export-template", "--manifest-dir", str(tmp_path)])
    assert r.exit_code == 1
    assert "crl-bench pilot" in r.stderr


def test_pilot_rejects_unknown_model() -> None:
    r = CliRunner().invoke(app, ["pilot", "--model", "no-such-model"])
    assert r.exit_code == 1
    assert "unknown model" in r.stderr
