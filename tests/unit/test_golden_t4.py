"""Golden-file regression for T4 (CI gate 4): recorded plans on the three synthetic letters.

The matrix (T1 for the ``#d`` inputs, T4 on ``#g`` and ``#d`` items, closed-book and retrieval,
2 trials) runs through the real executor, then ``verify run`` with a table-driven FakeVerifier
(``verifier-scores.json``: fixed synthetic scores, not a measurement), then the T4 scorer. The run
report, the verify counts and the score report must equal ``tests/fixtures/golden/t4/expected/``
byte for byte, and a second pass makes no model and no verifier call. A changed T4 prompt or input
makes a request unrecorded: re-record with ``python -m tests.golden_record --t4`` (empty
``responses-t4.jsonl``), then ``--t4-scores``, then ``GOLDEN_UPDATE=1 pytest`` this file.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path

import pytest

from crl_bench.providers.recorded import RecordedMissError, RecordedProvider
from crl_bench.schemas import Condition, Task
from tests.golden_world import (
    T4_EXPECTED,
    T4_RESPONSES,
    GoldenRun,
    golden_t4_matrix,
    load_t4_table,
    render_run_report,
    render_t4_score,
    run_golden,
    run_verify,
)


def _outputs(g: GoldenRun, fake_summary_lines: list[str], vcache: Path) -> dict[str, str]:
    return {
        "run-report-t4.md": render_run_report(g),
        "verify-counts.txt": "\n".join(fake_summary_lines) + "\n",
        "score-t4.md": render_t4_score(g, vcache),
    }


def _counts(summary: object) -> list[str]:
    lines = summary.lines()  # type: ignore[attr-defined]
    return [ln for ln in lines if not ln.startswith("wall time")]  # the clock is not golden


@pytest.mark.skip(
    reason="golden T4 fixture pending re-record on HPC after the citation-required schema (D-019)"
)
def test_golden_t4_matches_the_expected_files_and_a_second_pass_makes_no_calls(
    tmp_path: Path,
) -> None:
    provider = RecordedProvider(T4_RESPONSES)
    g = run_golden(tmp_path, lambda _a: nullcontext(provider), matrix=golden_t4_matrix())
    assert provider.calls > 0
    assert not g.result.plan.missing
    cells = [c for c in g.result.plan.cells if c.task is Task.T4_REMEDIATION]
    assert {c.condition for c in cells} == {Condition.CLOSED_BOOK, Condition.RETRIEVAL}
    assert {c.inputs for c in cells} == {"g", "d"}
    assert {c.trial for c in cells} == {0, 1}
    table = load_t4_table()
    fake, summary = run_verify(g, table, tmp_path / "vcache")
    assert summary.records > 0
    assert summary.new == len(fake.calls) > 0
    assert set(fake.calls) <= set(table)  # every pair the verifier asked for is in the fixture
    out = _outputs(g, _counts(summary), tmp_path / "vcache")
    if os.environ.get("GOLDEN_UPDATE") == "1":
        T4_EXPECTED.mkdir(exist_ok=True)
        for name, text in out.items():
            (T4_EXPECTED / name).write_text(text, "utf-8")
    for name, text in out.items():
        assert text == (T4_EXPECTED / name).read_text("utf-8"), f"{name} differs from the golden"
    before = provider.calls
    again = run_golden(tmp_path, lambda _a: nullcontext(provider), matrix=golden_t4_matrix())
    assert provider.calls == before  # no model call on a resume
    assert again.result.summary.new == 0
    fake2, summary2 = run_verify(again, table, tmp_path / "vcache")
    assert fake2.calls == []  # no verifier call: every score is cached
    assert summary2.new == 0
    assert summary2.pairs == summary.pairs
    assert (
        _outputs(again, _counts(summary2), tmp_path / "vcache")["score-t4.md"] == out["score-t4.md"]
    )
    assert (
        _outputs(again, _counts(summary2), tmp_path / "vcache")["run-report-t4.md"]
        == out["run-report-t4.md"]
    )


def test_a_changed_t4_prompt_demands_a_rerecord(tmp_path: Path) -> None:
    import shutil

    from crl_bench.prompts import PROMPTS_DIR

    prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS_DIR, prompts)
    target = prompts / "t4_remediation_closed.v1.md"
    target.write_bytes(target.read_bytes().replace(b"a", b"b", 1))  # one byte
    provider = RecordedProvider(T4_RESPONSES)
    with pytest.raises(RecordedMissError, match=r"no recorded response for .*re-record"):
        run_golden(
            tmp_path / "work", lambda _a: nullcontext(provider), prompts_dir=prompts,
            matrix=golden_t4_matrix(),
        )  # fmt: skip


def test_the_t4_reports_are_text_free() -> None:
    import json

    texts = {n: (T4_EXPECTED / n).read_text("utf-8") for n in
             ("score-t4.md", "run-report-t4.md", "verify-counts.txt")}  # fmt: skip
    assert "SYNTHETIC" not in texts["score-t4.md"]
    assert "crl-syn" not in texts["score-t4.md"]
    assert "DEV — not a headline result" in texts["score-t4.md"]
    # no recorded plan text (an action, an assumption, a missing-information entry) in any report
    secrets: set[str] = set()
    for line in T4_RESPONSES.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out = json.loads(json.loads(line)["response"]["text"])
        except (ValueError, KeyError, TypeError):
            continue
        if not isinstance(out, dict):
            continue
        for a in out.get("actions", []):
            if isinstance(a, dict):
                secrets.add(str(a.get("action", "")))
        secrets.update(str(x) for x in out.get("assumptions", []))
        secrets.update(str(x) for x in out.get("missing_information", []))
    secrets = {x for x in secrets if len(x) >= 12}
    assert len(secrets) >= 20  # the check has something to look for
    for name, text in texts.items():
        assert not [x for x in secrets if x in text], name
