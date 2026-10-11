"""Gold-free citation validity on the unannotated test letters (D-016 item 6)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import crl_bench.evaluation.gold_free as gf
import crl_bench.runs.matrix as matrix_mod
from crl_bench.cli import app
from crl_bench.evaluation.score import ScoreError
from crl_bench.hashing import cache_key
from crl_bench.prompts import load_prompt
from crl_bench.references.resolve import Catalogs
from crl_bench.runs.matrix import TestGateError, fields_sha256
from crl_bench.schemas import Condition, RunKey, RunRecord, Task
from tests.unit.test_score import NOW, SCHEMA_SHA, VERSION, _gold_letter, _t23

EXPORT = "2026-10-05"
MODEL = "fake"
T1_OUT = json.dumps(
    {
        "deficiencies": [
            {"quote": "quote one", "summary": "s", "fda_requests": []},
            {"quote": "quote two", "summary": "s", "fda_requests": []},
        ],
        "abstain_reason": None,
    }
)


def _rec(
    item: str, task: Task, raw: str, input_sha: str, prompt: str, *, status: str = "ok",
    cond: Condition = Condition.CLOSED_BOOK,
) -> RunRecord:  # fmt: skip
    key = RunKey(
        task=task, condition=cond, item_id=item, model=MODEL, model_version=VERSION,
        prompt_sha256=prompt, input_sha256=input_sha, output_schema_sha256=SCHEMA_SHA,
        params={"temperature": 0.7, "seed": 100, "trial_id": 0}, trial_id=0,
    )  # fmt: skip
    return RunRecord(
        key=key, cache_key=cache_key(key), status=status,  # type: ignore[arg-type]
        raw_response=raw, started_at=NOW, finished_at=NOW,
    )  # fmt: skip


def _letters_manifest(man: Path) -> None:
    rows = []
    for lid in ("crl-s1", "crl-u1", "crl-u2"):
        rows.append(
            {
                "letter_id": lid, "source_archive": "approved", "source_file_name": "x.pdf",
                "letter_date": date(2020, 1, 1).isoformat(), "letter_type": None,
                "application_numbers": ["NDA 1"], "application_type": "NDA",
                "company_name": None, "family_id": f"fam-{lid[-2:]}", "text_sha256": "a" * 64,
                "text_chars": 10,
            }
        )  # fmt: skip
    (man / f"openfda-crl-{EXPORT}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (man / f"split-{EXPORT}.json").write_text(
        json.dumps({"letter_ids": {"dev": [], "test": ["crl-s1", "crl-u1", "crl-u2"]}})
    )


def _world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    man = tmp_path / "man"
    man.mkdir()
    _letters_manifest(man)
    monkeypatch.setattr(matrix_mod, "load_gold", lambda *a, **k: [_gold_letter("crl-s1")])
    from crl_bench.runs.cache import ResponseCache

    cache = ResponseCache(tmp_path / "runs" / "cache")
    t1p, t23p = load_prompt("t1_extraction.v2"), load_prompt("t2t3_classify_map_closed.v1")
    sha = {q: fields_sha256({"deficiency_text": q}) for q in ("quote one", "quote two")}
    cfr = {"reference": "21 CFR 211.68(a)", "citation_ids": ["made#up#0"]}
    nonexistent = {"reference": "21 CFR 211.99999", "citation_ids": []}
    for letter in ("crl-s1", "crl-u1", "crl-u2"):
        cache.put(_rec(letter, Task.T1_EXTRACTION, T1_OUT, "b" * 64, t1p.sha256))
    plan: list[tuple[str, str, str, str]] = [
        ("crl-u1#d1", "quote one", json.dumps(_t23("product_quality", 0.9, [cfr])), "ok"),
        ("crl-u1#d2", "quote two", json.dumps(_t23("product_quality", 0.9, [])), "ok"),
        ("crl-u2#d1", "quote one", "not json", "format_failure"),
        ("crl-u2#d2", "quote two", json.dumps(_t23("labeling", 0.5, [cfr, nonexistent])), "ok"),
        ("crl-s1#d1", "quote one", json.dumps(_t23("labeling", 0.5, [cfr])), "ok"),  # the sample
    ]
    for item, quote, raw, status in plan:
        cache.put(_rec(item, Task.T2_CLASSIFICATION, raw, sha[quote], t23p.sha256, status=status))
    return {"man": man, "runs": tmp_path / "runs", "cache": cache, "tmp": tmp_path}


def _run(w: dict[str, Any], catalogs: Catalogs | None, **over: Any) -> str:
    args: dict[str, Any] = {
        "gold_version": "v1", "model": MODEL, "model_version": None,
        "condition": Condition.CLOSED_BOOK, "corpus": None, "t1_prompt": "t1_extraction.v2",
        "t23_prompt": None, "trials": None, "gold_dir": w["tmp"] / "gold",
        "manifest_dir": w["man"], "catalog_dir": w["tmp"], "runs_dir": w["runs"],
        "contexts_dir": w["tmp"] / "ctx", "tag_exists": lambda _t: True, "export": EXPORT,
        "catalogs": catalogs, "n_resamples": 20,
    }  # fmt: skip
    return gf.run_gold_free(**{**args, **over})


def test_rates_match_hand_computed_values_and_the_sample_letter_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    w = _world(tmp_path, monkeypatch)
    text = _run(w, real_catalogs)
    assert text.startswith("> **GOLD-FREE")
    # 4 expected samples on the two unannotated letters; the sample letter's record is not input
    assert "expected samples 4; present 4; excluded stale records: 0" in text
    assert "completed records 4: ok 3, format_failure 1, refusal 0" in text
    assert "first-attempt pass: 0.750 (3/4)" in text
    assert "format-failure rate: 0.250" in text
    assert "refusal rate: 0.000" in text
    assert "| cfr | 0 | 2 | 0 | 0 | 0 | 1 | 3 |" in text  # 211.68(a) twice, 211.99999 once
    assert "lower bound): 0.333" in text  # 1 verified_invalid of 3 rows
    # two references cite made-up passage ids (closed-book): u1#d1 and u2#d2
    assert "2 references in 2 samples, 2 ids" in text
    assert "no gold was used" in text
    for fragment in ("quote one", "Dear Sponsor"):
        assert fragment not in text
    assert text == _run(w, real_catalogs)  # deterministic


def test_a_sample_letter_among_the_records_is_a_hard_error(real_catalogs: Catalogs) -> None:
    t23p = load_prompt("t2t3_classify_map_closed.v1")
    rec = _rec("crl-s1#d1", Task.T2_CLASSIFICATION, json.dumps(_t23("labeling", 0.5, [])),
               "c" * 64, t23p.sha256)  # fmt: skip
    with pytest.raises(gf.SampleLetterError, match="gold-sample letters"):
        gf.gold_free_samples(
            [rec], letter_info={"crl-s1": (None, "fam")}, sample_letters=frozenset({"crl-s1"}),
            catalogs=real_catalogs,
        )  # fmt: skip
    assert issubclass(gf.SampleLetterError, ScoreError)


def test_refused_before_the_gate_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = _world(tmp_path, monkeypatch)
    with pytest.raises(TestGateError, match="gold-v1"):
        _run(w, None, tag_exists=lambda _t: False)  # no tag
    monkeypatch.undo()  # no patched gold either: frozen gold does not load
    with pytest.raises(TestGateError, match="does not load"):
        _run(w, None)


def test_cli_refuses_without_the_frozen_gold_and_with_redirected_inputs(tmp_path: Path) -> None:
    runner = CliRunner()
    base = ["score", "gold-free", "--gold", "v1", "--model", "m", "--out", str(tmp_path / "o.md")]
    res = runner.invoke(app, base)
    assert res.exit_code == 1
    assert "refused" in res.output
    res = runner.invoke(app, [*base, "--gold-dir", str(tmp_path)])
    assert res.exit_code == 1
    assert "defaults" in res.output
    assert not (tmp_path / "o.md").exists()


def test_oracle_is_not_a_gold_free_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = _world(tmp_path, monkeypatch)
    with pytest.raises(ScoreError, match="gold inputs only"):
        _run(w, None, condition=Condition.ORACLE)


def test_retrieval_in_context_id_rate(real_catalogs: Catalogs) -> None:
    from crl_bench.evaluation.score import in_context_rate, out_of_context_share
    from crl_bench.schemas import ContextBundle, PassageRef

    def bundle(item: str) -> ContextBundle:
        return ContextBundle(
            item_id=item, condition=Condition.RETRIEVAL, letter_date=date(2020, 1, 1),
            query_sha256="a" * 64,
            passages=[PassageRef(chunk_id=c, retriever_rank=i + 1)
                      for i, c in enumerate(["d-a#s#0", "d-b#s#0"])],
            order_seed="b" * 64, corpus_version="v1", retrieval_config_sha256="c" * 64,
        )  # fmt: skip

    t23p = load_prompt("t2t3_classify_map_rag.v1")

    def rec(item: str, ids: list[str]) -> RunRecord:
        refs = [{"reference": "21 CFR 211.68", "citation_ids": ids}] if ids else []
        return _rec(item, Task.T2_CLASSIFICATION, json.dumps(_t23("labeling", 0.5, refs)),
                    "c" * 64, t23p.sha256, cond=Condition.RETRIEVAL)  # fmt: skip

    recs = [
        rec("crl-u1#d1", ["d-a#s#0", "d-b#s#0", "d-z#s#0"]),  # 2 in context, 1 out
        rec("crl-u2#d1", ["d-a#s#0"]),  # 1 in context
        rec("crl-u2#d2", []),  # cites nothing: not eligible
    ]
    _t3, rag = gf.gold_free_samples(
        recs,
        letter_info={"crl-u1": (None, "fam-u1"), "crl-u2": (None, "fam-u2")},
        sample_letters=frozenset(), catalogs=real_catalogs,
        bundles={i: bundle(i) for i in ("crl-u1#d1", "crl-u2#d1", "crl-u2#d2")},
    )  # fmt: skip
    assert in_context_rate(rag) == pytest.approx(3 / 4)  # 3 of the 4 cited ids
    assert out_of_context_share(rag) == pytest.approx(1 / 2)  # 1 of the 2 citing samples
