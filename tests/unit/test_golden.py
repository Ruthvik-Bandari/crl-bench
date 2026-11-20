"""Golden-file regression (CI gate 4): recorded model responses on three synthetic letters.

The matrix (T1, ``#g`` and ``#d`` T2+T3, closed-book and retrieval, 2 trials) runs through the real
executor, BM25 contexts, the run report and the scorer, with a provider that replays
``tests/fixtures/golden/responses.jsonl``. The report and the scores must equal the expected files
byte for byte. A changed prompt or input makes a request unrecorded and the test says to
re-record. Regenerate the expected files (after a deliberate change) with ``GOLDEN_UPDATE=1``.
"""

from __future__ import annotations

import json
import os
import shutil
from contextlib import nullcontext
from pathlib import Path

import pytest

from crl_bench.prompts import PROMPTS_DIR
from crl_bench.providers.recorded import RecordedMissError, RecordedProvider
from crl_bench.schemas import Condition
from tests.golden_world import (
    GOLDEN,
    GoldenRun,
    render_run_report,
    render_score,
    run_golden,
)

EXPECTED = GOLDEN / "expected"
RESPONSES = GOLDEN / "responses.jsonl"


def _outputs(g: GoldenRun) -> dict[str, str]:
    return {
        "run-report.md": render_run_report(g),
        "score-closed_book.md": render_score(g, Condition.CLOSED_BOOK),
        "score-retrieval.md": render_score(g, Condition.RETRIEVAL),
    }


def test_golden_matrix_matches_the_expected_files_and_a_second_pass_makes_no_calls(
    tmp_path: Path,
) -> None:
    provider = RecordedProvider(RESPONSES)
    g = run_golden(tmp_path, lambda _a: nullcontext(provider))
    assert provider.calls > 0
    assert not g.result.plan.missing
    out = _outputs(g)
    assert "| 1 | 91.7% (11/12) |" in out["run-report.md"]  # the repaired answer is in the gate
    if os.environ.get("GOLDEN_UPDATE") == "1":
        EXPECTED.mkdir(exist_ok=True)
        for name, text in out.items():
            (EXPECTED / name).write_text(text, "utf-8")
    for name, text in out.items():
        assert text == (EXPECTED / name).read_text("utf-8"), f"{name} differs from the golden file"
    before = provider.calls
    again = run_golden(tmp_path, lambda _a: nullcontext(provider))  # a resume on the same cache
    assert provider.calls == before  # 0 calls
    assert again.result.summary.new == 0
    assert _outputs(again) == out


def test_a_one_byte_prompt_change_demands_a_rerecord(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS_DIR, prompts)
    target = prompts / "t2t3_classify_map_closed.v1.md"
    raw = target.read_bytes()
    target.write_bytes(raw.replace(b"a", b"b", 1))  # one byte
    provider = RecordedProvider(RESPONSES)
    with pytest.raises(RecordedMissError, match=r"no recorded response for .*re-record"):
        run_golden(tmp_path / "work", lambda _a: nullcontext(provider), prompts_dir=prompts)


def test_the_fixture_documents_its_one_synthetic_invalid_answer() -> None:
    rows = [json.loads(x) for x in RESPONSES.read_text("utf-8").splitlines() if x.strip()]
    synthetic = [r for r in rows if r.get("synthetic")]
    assert len(synthetic) == 1
    assert "not_a_category" in synthetic[0]["response"]["text"]
    assert "synthetic" in (GOLDEN / "README.md").read_text("utf-8").lower()
    assert len({r["request_sha256"] for r in rows}) == len(rows)  # append-only, no duplicates


def test_src_imports_nothing_from_tests() -> None:
    import ast

    root = Path(__file__).resolve().parents[2] / "src"
    offenders = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            names = (
                [a.name for a in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            )  # fmt: skip
            if any(n == "tests" or n.startswith("tests.") for n in names):
                offenders.append(f"{path.name}: {names}")
    assert offenders == []


def test_recording_refuses_a_non_empty_file(tmp_path: Path) -> None:
    from crl_bench.providers.recorded import RecordingExistsError, RecordingProvider

    existing = tmp_path / "responses.jsonl"
    existing.write_text('{"x": 1}\n')
    with pytest.raises(RecordingExistsError, match="append-only"):
        RecordingProvider(RecordedProvider(RESPONSES), existing)
