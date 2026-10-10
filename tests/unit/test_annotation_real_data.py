"""Smoke test on real letters (skipped when data/interim is absent, e.g. in CI).

Synthetic fixtures hid a bug once: the canonical (PDF-derived) text legitimately differs from the
raw openFDA text whose hash the letters manifest records. This runs the actual CLI end to end.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from crl_bench.annotation.presegment import presegment
from crl_bench.cli import app
from crl_bench.schemas import ExtractedLetter, GoldLetter, LetterRecord

ROOT = Path(__file__).resolve().parents[2]
EXPORT = "2026-10-05"
EXTRACTED = ROOT / "data" / "interim" / "letters" / EXPORT / "extracted.jsonl"
MANIFESTS = ROOT / "data" / "manifests"

pytestmark = pytest.mark.skipif(not EXTRACTED.is_file(), reason="data/interim not present")
runner = CliRunner()


def _pick() -> list[str]:
    """First letter (sorted by id, with a pre-segmenter proposal) of each kind:
    approved/pdf, approved/openfda, unapproved."""
    archive = {}
    for line in (MANIFESTS / f"openfda-crl-{EXPORT}.jsonl").read_text("utf-8").splitlines():
        rec = LetterRecord.model_validate_json(line)
        archive[rec.letter_id] = rec.source_archive
    wanted = [("approved", "pdf"), ("approved", "openfda"), ("unapproved", None)]
    picked: dict[tuple[str, str | None], str] = {}
    with EXTRACTED.open(encoding="utf-8") as fh:
        rows = sorted(
            (ExtractedLetter.model_validate_json(x) for x in fh), key=lambda r: r.letter_id
        )
    for row in rows:
        a = archive[row.letter_id]
        for key in wanted:
            if (
                key not in picked
                and presegment(row.text)
                and a == key[0]
                and key[1] in (None, row.text_source)
            ):
                picked[key] = row.letter_id
    assert len(picked) == 3
    return [picked[k] for k in wanted]


def test_export_then_import_three_real_letters(tmp_path: Path) -> None:
    ids = _pick()
    tasks_path, export_path, out = tmp_path / "t.json", tmp_path / "e.json", tmp_path / "g.jsonl"
    dirs = [
        "--manifest-dir",
        str(MANIFESTS),
        "--interim-dir",
        str(ROOT / "data" / "interim"),
    ]
    res = runner.invoke(
        app,
        ["annotate", "export-tasks", "--letters", ",".join(ids), "--out", str(tasks_path), *dirs],
    )
    assert res.exit_code == 0, res.output
    tasks = json.loads(tasks_path.read_text("utf-8"))
    assert [t["data"]["letter_id"] for t in tasks] == ids

    export: list[dict[str, Any]] = []
    for i, task in enumerate(tasks, start=1):
        assert task["predictions"], task["data"]["letter_id"]
        accepted: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in task["predictions"][0]["result"]:
            accepted.append({**item, "origin": "prediction"})
            if item["type"] == "labels" and item["id"] not in seen:
                seen.add(item["id"])
                accepted.append(
                    {
                        "id": item["id"],
                        "from_name": "primary_category",
                        "to_name": "text",
                        "type": "choices",
                        "value": {
                            "start": item["value"]["start"],
                            "end": item["value"]["end"],
                            "text": item["value"]["text"],
                            "choices": ["product_quality"],
                        },
                    }
                )
        export.append(
            {
                "id": i,
                "data": task["data"],
                "predictions": task["predictions"],
                "annotations": [
                    {"result": accepted, "was_cancelled": False, "parent_prediction": i}
                ],
            }
        )
    export_path.write_text(json.dumps(export), "utf-8")

    res = runner.invoke(
        app,
        [
            "annotate",
            "import",
            str(export_path),
            "--annotator-alias",
            "A1",
            "--out",
            str(out),
            *dirs,
            "--catalog-dir",
            str(ROOT / "data" / "catalogs"),
        ],
    )
    assert res.exit_code == 0, res.output
    gold = [GoldLetter.model_validate_json(x) for x in out.read_text("utf-8").splitlines()]
    assert [g.letter_id for g in gold] == ids
    for g in gold:
        assert g.deficiencies
        refs = [r for d in g.deficiencies for r in d.references]
        assert all(r.origin == "prediction_accepted" for r in refs)
