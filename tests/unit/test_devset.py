"""The verifier dev set: drawing, packet, sheets, tau*, the lock (FakeVerifier only)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.evaluation.retrieval_eval import RetrievalEvalError
from crl_bench.retrieval import ChunkStore
from crl_bench.runs.contexts import usable_bundles  # noqa: F401
from crl_bench.runs.matrix import output_schemas
from crl_bench.schemas import Condition, Task, ThresholdLock
from crl_bench.verification import devset as ds
from crl_bench.verification import devset_run as dr
from crl_bench.verification.base import FakeVerifier, load_verifier_config
from crl_bench.verification.run import verify_matrix
from crl_bench.verification.support import VerifierCache
from tests.unit.test_execute import _cfg
from tests.unit.test_verify_run import VERSIONS, _setup, _t4_reply

REPO = Path(__file__).resolve().parents[2]
EXPORT = "2026-10-05"


def _cand(i: int, cond: str = "retrieval", basis: str = "model_inference", item: str | None = None,
          letter: str | None = None) -> ds.Candidate:  # fmt: skip
    item = item or f"L{i}#d1"
    letter = letter or item.split("#")[0]
    unit = ds.DevsetUnit(
        unit_id=f"{i:064x}:a0:c0", item_id=item, claim_sha256="a" * 64,
        cited_in_context=["g-a#body#0"],
        stratum=f"{cond}/{basis}", letter_id=letter, family_id=f"fam-{letter}",
    )  # fmt: skip
    return ds.Candidate(unit, cond, item)


def _pool() -> list[ds.Candidate]:
    out = [_cand(i, "retrieval", "model_inference") for i in range(30)]
    out += [_cand(100 + i, "retrieval", "guidance_supported") for i in range(10)]
    out += [_cand(200 + i, "oracle", "guidance_supported") for i in range(20)]
    return out


# --- drawing ---------------------------------------------------------------------------------


def test_the_draw_is_seeded_stable_and_independent_of_input_order() -> None:
    pool = _pool()
    a = ds.draw(pool, 24, 7)
    b = ds.draw(list(reversed(pool)), 24, 7)
    assert [c.unit.unit_id for c in a] == [c.unit.unit_id for c in b]
    assert len(a) == 24
    assert [c.unit.unit_id for c in ds.draw(pool, 24, 8)] != [c.unit.unit_id for c in a]


def test_strata_are_sized_by_largest_remainder() -> None:
    chosen = ds.draw(_pool(), 24, 7)
    by: dict[str, int] = {}
    for c in chosen:
        by[c.unit.stratum] = by.get(c.unit.stratum, 0) + 1
    # sizes 30 / 10 / 20 of 60: quotas 12 / 4 / 8
    assert by == {
        "retrieval/model_inference": 12,
        "retrieval/guidance_supported": 4,
        "oracle/guidance_supported": 8,
    }
    assert ds._largest_remainder({"a": 1, "b": 1, "c": 1}, 2) == {"a": 1, "b": 1, "c": 0}


def test_at_most_two_claims_per_item_and_a_shortfall_refuses() -> None:
    crowded = [_cand(i, item="L1#d1") for i in range(6)] + [_cand(10 + i) for i in range(3)]
    chosen = ds.draw(crowded, 5, 1)
    assert sum(c.item_id == "L1#d1" for c in chosen) == 2
    with pytest.raises(ds.DevsetError, match="only 5 eligible"):
        ds.draw(crowded, 6, 1)


def test_extending_appends_and_keeps_the_item_cap() -> None:
    pool = _pool()
    first = ds.draw(pool, 10, 3)
    more = ds.draw(pool, 16, 3, taken=[c.unit for c in first])
    assert len(more) == 6
    ids = {c.unit.unit_id for c in first} | {c.unit.unit_id for c in more}
    assert len(ids) == 16


def test_overlap_is_twenty_percent_seeded() -> None:
    ids = [f"u{i}" for i in range(50)]
    ov = ds.draw_overlap(ids, 5, "50")
    assert len(ov) == 10
    assert ov == ds.draw_overlap(ids, 5, "50")
    assert ov != ds.draw_overlap(ids, 6, "50")


# --- tau* ------------------------------------------------------------------------------------


def _s(uid: str, score: float, label: str, fam: str = "f") -> ds.Scored:
    return ds.Scored(uid, fam, score, label)  # type: ignore[arg-type]


def test_tau_star_on_hand_data() -> None:
    units = [
        _s("a", 0.9, "supported"), _s("b", 0.8, "supported"), _s("c", 0.7, "supported"),
        _s("d", 0.2, "not_supported"), _s("e", 0.1, "not_supported"), _s("f", 0.3, "not_supported"),
    ]  # fmt: skip
    tau, bacc = ds.fit_tau(units, 0.01)
    assert bacc == 1.0
    # every tau in (0.3, 0.7] separates perfectly: the one nearest 0.5 wins
    assert tau == 0.5
    assert ds.balanced_accuracy(units, 0.75) == pytest.approx((2 / 3 + 1) / 2)
    assert ds.confusion(units, 0.5) == (3, 0, 3, 0)


def test_tau_ties_go_to_nearest_half_then_the_lower() -> None:
    units = [_s("a", 0.9, "supported"), _s("b", 0.1, "not_supported")]
    # perfect for tau in (0.1, 0.9]; 0.5 is in the grid
    assert ds.fit_tau(units, 0.01)[0] == 0.5
    units2 = [_s("a", 0.9, "supported"), _s("b", 0.6, "not_supported")]
    # perfect for tau in (0.6, 0.9]: nearest 0.5 is 0.61
    assert ds.fit_tau(units2, 0.01)[0] == 0.61
    units3 = [_s("a", 0.5, "supported"), _s("b", 0.3, "not_supported")]
    # grid step 0.2 gives 0.2 0.4 0.6 0.8; perfect only at 0.4: unique
    assert ds.fit_tau(units3, 0.2)[0] == 0.4


def test_equidistant_ties_take_the_lower_tau() -> None:
    units = [_s("a", 0.62, "supported"), _s("b", 0.3, "not_supported")]
    # perfect for tau in (0.3, 0.62]; on a 0.2 grid: 0.4 and 0.6 are both 0.1 from 0.5
    assert ds.fit_tau(units, 0.2)[0] == 0.4


def test_equidistant_ties_take_the_lower_tau_on_the_0_01_grid() -> None:
    units = [_s("a", 0.415, "supported"), _s("b", 0.9, "supported"),
             _s("c", 0.585, "not_supported"), _s("d", 0.1, "not_supported")]  # fmt: skip
    assert ds.fit_tau(units, 0.01) == (0.41, 0.75)


def test_one_class_only_refuses() -> None:
    with pytest.raises(ds.DevsetError, match="both supported and not_supported"):
        ds.fit_tau([_s("a", 0.9, "supported"), _s("b", 0.8, "supported")], 0.1)


def test_sensitivity_rows_hold_aggregates() -> None:
    units = [_s("a", 0.9, "supported"), _s("b", 0.1, "not_supported")]
    rows = ds.sensitivity(units, 0.25)
    assert [r[0] for r in rows] == [0.25, 0.5, 0.75]
    assert rows[1][1:] == (1.0, 1.0, 1.0, 0.5)


# --- sheets ----------------------------------------------------------------------------------


def test_sheets_keep_typed_labels_on_re_export_and_validation_catches_gaps(tmp_path: Path) -> None:
    path = tmp_path / "sheet.csv"
    ds.write_sheet(path, ["u2", "u1", "u3"])
    assert path.read_text().splitlines()[0] == "unit_id,label,rule"
    rows = list(csv.DictReader(path.read_text().splitlines()))
    assert [r["unit_id"] for r in rows] == ["u1", "u2", "u3"]
    assert {r["label"] for r in rows} == {""}
    rows[0]["label"], rows[0]["rule"] = "supported", "V1"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, ["unit_id", "label", "rule"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    ds.write_sheet(path, ["u1", "u2", "u3"])
    sheet = ds.read_sheet(path)
    assert sheet["u1"] == ("supported", "V1")
    with pytest.raises(ds.DevsetError, match="without a valid label"):
        ds.validate_sheet(sheet, ["u1", "u2", "u3"], "R1")
    full = {"u1": ("supported", "V1"), "u2": ("not_supported", ""), "u3": ("unclear", "V3")}
    ds.validate_sheet(full, ["u1", "u2", "u3"], "R1")
    with pytest.raises(ds.DevsetError, match=r"1 unit\(s\) missing"):
        ds.validate_sheet({k: v for k, v in full.items() if k != "u3"}, ["u1", "u2", "u3"], "R1")
    with pytest.raises(ds.DevsetError, match="1 unexpected"):
        ds.validate_sheet({**full, "u9": ("supported", "")}, ["u1", "u2", "u3"], "R1")
    with pytest.raises(ds.DevsetError, match="rule outside"):
        ds.validate_sheet({**full, "u1": ("supported", "V9")}, ["u1", "u2", "u3"], "R1")
    with pytest.raises(ds.DevsetError, match=r"unclear unit\(s\) without rule V3"):
        ds.validate_sheet({**full, "u3": ("unclear", "V1")}, ["u1", "u2", "u3"], "R1")
    with pytest.raises(ds.DevsetError, match=r"unclear unit\(s\) without rule V3"):
        ds.validate_sheet({**full, "u3": ("unclear", "")}, ["u1", "u2", "u3"], "R1")


def test_frozen_files_refuse_other_bytes(tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    assert ds.write_frozen(p, "a\n", "the lock") == "wrote"
    assert ds.write_frozen(p, "a\n", "the lock") == "unchanged"
    with pytest.raises(ds.DevsetError, match="frozen"):
        ds.write_frozen(p, "b\n", "the lock")


# --- end to end on a synthetic run -----------------------------------------------------------


def _manifests(tmp_path: Path, dev: list[str], test: list[str]) -> Path:
    man = tmp_path / "man"
    man.mkdir(parents=True)
    (man / f"split-{EXPORT}.json").write_text(
        json.dumps({"letter_ids": {"dev": dev, "test": test}})
    )
    (man / f"gold-sample-{EXPORT}.json").write_text(json.dumps({"letter_ids": []}))
    (man / f"openfda-crl-{EXPORT}.jsonl").write_text("")
    return man


def _source(m: Any, store: Any, resolved: Any, ctx: Any) -> dr.Source:
    from crl_bench.prompts import load_prompt

    rows = [
        (r.cache_key, r.key.condition.value, r.key.item_id, r)
        for r in sorted(store.cache.iter_records(), key=lambda r: r.cache_key)
        if r.key.task is Task.T4_REMEDIATION
        and r.key.condition is Condition.RETRIEVAL
        and r.key.trial_id in ds.TRIALS
    ]
    return dr.Source(
        m.model_copy(update={"models": ["fake"]}), "fake", resolved, store, ctx,
        VERSIONS["fake"], load_prompt(m.prompts.T1).sha256, {"L1": "fam"}, rows,
        output_schemas({"fake": _cfg()}),
    )  # fmt: skip


@pytest.fixture
def world(tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]) -> dict[str, Any]:
    cs, bundle = store_and_bundle
    m, store, resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(bundle.passage_ids[0]))
    src = _source(m, store, resolved, ctx)
    man_dir = _manifests(tmp_path, ["L1", "L2"], ["T9"])
    return {"src": src, "cs": cs, "man_dir": man_dir, "ann": tmp_path / "annotation",
            "tmp": tmp_path, "bundle": bundle}  # fmt: skip


def _opaque(w: dict[str, Any], man: ds.DevsetManifest, rater: str) -> dict[str, str]:
    return ds.opaque_ids(man, rater, ds.load_salt(w["ann"], man))


def _draw(w: dict[str, Any], n: int = 2) -> ds.DevsetManifest:
    name, man, status = dr.run_sample(
        w["src"], n=n, devset="v1-smoke", manifest_dir=w["man_dir"], export=EXPORT,
        annotation_dir=w["ann"], is_ignored=lambda _p: True,
    )  # fmt: skip
    assert (name, status) == ("verifier-devset-v1-smoke.json", "wrote")
    return man


def test_sample_freezes_a_text_free_manifest_and_a_second_draw_refuses(
    world: dict[str, Any],
) -> None:
    man = _draw(world)
    assert man.n == 2
    assert (man.shortfall, man.requested_n) == (198, 200)
    path = ds.manifest_path(world["man_dir"], "v1-smoke")
    text = path.read_text()
    assert "Run it." not in text
    assert "L1" in text  # letter and family ids only
    with pytest.raises(ds.DevsetError, match="second draw refuses"):
        dr.run_sample(world["src"], n=2, devset="v1-smoke", manifest_dir=world["man_dir"],
                      export=EXPORT)  # fmt: skip
    assert len({u.unit_id for u in man.units}) == 2
    assert set(man.overlap) <= {u.unit_id for u in man.units}


def test_a_test_split_letter_in_the_source_refuses(world: dict[str, Any]) -> None:
    man = _manifests(world["tmp"] / "other", ["L2"], ["L1"])  # L1 is now a test letter
    with pytest.raises(RetrievalEvalError, match="verifier dev set is dev only"):
        dr.run_sample(world["src"], n=2, devset="x", manifest_dir=man, export=EXPORT)


def test_the_packet_hides_model_condition_trial_basis_and_score(world: dict[str, Any]) -> None:
    man = _draw(world)
    pkt, sheet, count = dr.run_export(
        world["src"], man, world["cs"], "R1", annotation_dir=world["ann"],
        is_ignored=lambda _p: True,
    )  # fmt: skip
    assert count == 2
    text = pkt.read_text().lower()
    for word in ("model", "condition", "trial", "basis", "score", "retrieval", "oracle",
                 "closed", "fake", "guidance_supported", "model_inference"):  # fmt: skip
        assert word not in text, word
    assert "claim: **run it.**" in text
    assert "deficiency:" in text
    assert re.search(r"\[g-[a-z0-9#]+\]", text) or "[" in text
    rows = list(csv.DictReader(sheet.read_text().splitlines()))
    assert len(rows) == 2
    assert {r["label"] for r in rows} == {""}
    assert sheet.read_text() == ds.sheet_path(world["ann"], man.label, "R1").read_text()


def test_the_packet_path_must_be_git_ignored(world: dict[str, Any]) -> None:
    from crl_bench.runs.report import UnignoredOutputError

    man = _draw(world)
    with pytest.raises(UnignoredOutputError):
        dr.run_export(world["src"], man, world["cs"], "R1", annotation_dir=world["ann"],
                      is_ignored=lambda _p: False)  # fmt: skip
    assert ds.packet_path(Path("annotation"), "v1", "R1") == Path(
        "annotation/verifier/packet-v1-R1.md"
    )
    import subprocess

    ok = subprocess.run(  # noqa: S603
        ["git", "-C", str(REPO), "check-ignore", "-q", "annotation/verifier/packet-v1-R1.md"],  # noqa: S607
        check=False,
    ).returncode
    assert ok == 0


def _label_all(w: dict[str, Any], man: ds.DevsetManifest, labels: list[str]) -> None:
    opaque = sorted(_opaque(w, man, "R1"))  # raters label opaque ids only
    ds.write_sheet(ds.sheet_path(w["ann"], man.label, "R1"), opaque)
    rows = []
    for u, lab in zip(opaque, labels, strict=True):
        rows.append({"unit_id": u, "label": lab, "rule": "V3" if lab == "unclear" else "V1"})
    with ds.sheet_path(w["ann"], man.label, "R1").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, ["unit_id", "label", "rule"], lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def test_import_checks_the_exact_unit_set_and_r2_is_the_overlap(world: dict[str, Any]) -> None:
    man = _draw(world)
    ds.write_sheet(ds.sheet_path(world["ann"], man.label, "R1"), sorted(_opaque(world, man, "R1")))
    with pytest.raises(ds.DevsetError, match="without a valid label"):
        dr.run_import(man, "R1", world["ann"])
    _label_all(world, man, ["supported", "unclear"])
    assert dr.run_import(man, "R1", world["ann"]) == {
        "supported": 1, "unclear": 1,
    }  # fmt: skip
    ds.write_sheet(
        ds.sheet_path(world["ann"], man.label, "R2"), [u.unit_id for u in man.units]
    )  # all, not overlap
    with pytest.raises(ds.DevsetError, match="unexpected"):
        dr.run_import(man, "R2", world["ann"])


def _score(w: dict[str, Any], man: ds.DevsetManifest, table: dict[str, float]) -> Path:
    """Cache verifier scores for the units' claims (every unit gets its table value)."""
    cache = VerifierCache(w["tmp"] / "runs" / "verifier")
    fake = FakeVerifier({}, default=0.0)
    cfg, _ = load_verifier_config(REPO / "configs" / "verifier.yaml")
    del cfg
    verify_matrix(
        w["src"].m, w["src"].resolved, w["src"].store, w["src"].contexts, w["cs"], fake, cache,
        conditions=(Condition.RETRIEVAL,), versions=VERSIONS, cfgs={"fake": _cfg()}
    )  # fmt: skip
    return cache.root


def test_threshold_needs_complete_labels_and_scores_then_freezes_a_lock(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    man = _draw(world)
    # the real configured verifier is not run: cache FakeVerifier scores under ITS version, and
    # point the threshold step at that version through the config loader
    fake = FakeVerifier({}, default=0.0)
    cache = VerifierCache(world["tmp"] / "runs" / "verifier")
    verify_matrix(world["src"].m, world["src"].resolved, world["src"].store,
                  world["src"].contexts, world["cs"], fake, cache,
                  conditions=(Condition.RETRIEVAL,), versions=VERSIONS,
                  cfgs={"fake": _cfg()})  # fmt: skip
    monkeypatch.setattr(dr, "verifier_version", lambda _c: fake.version)
    monkeypatch.setattr(dr, "verifier_config_sha256", lambda _c: fake.config_sha256)
    kw: dict[str, Any] = {
        "verifier_path": REPO / "configs" / "verifier.yaml", "runs_dir": world["tmp"] / "runs",
        "manifest_dir": world["man_dir"], "annotation_dir": world["ann"], "export": EXPORT,
        "n_resamples": 50, "reports_dir": world["tmp"] / "reports",
    }  # fmt: skip
    with pytest.raises(ds.DevsetError, match="no label sheet"):
        dr.run_threshold(man, world["src"], world["cs"], **kw)
    _label_all(world, man, ["supported", "not_supported"])
    # all units score 0.0 under the fake: labels cannot be separated, but the fit still runs
    lock, path, report = dr.run_threshold(man, world["src"], world["cs"], **kw)
    assert isinstance(lock, ThresholdLock)
    assert path == ds.lock_path(world["man_dir"], "v1-smoke")
    assert ThresholdLock.model_validate_json(path.read_text()) == lock
    assert lock.n_supported == 1
    assert lock.n_not_supported == 1
    text = report.read_text()
    assert "Run it." not in text
    assert "not a headline result" in text.lower() or "DEV" in text
    assert "| 0.05 |" in text
    before = path.read_text()
    # identical re-run: unchanged; another label sheet: the frozen lock refuses
    dr.run_threshold(man, world["src"], world["cs"], **kw)
    _label_all(world, man, ["not_supported", "supported"])
    with pytest.raises(ds.DevsetError, match="frozen"):
        dr.run_threshold(man, world["src"], world["cs"], **kw)
    assert path.read_text() == before


def test_threshold_refuses_a_unit_whose_letter_is_in_the_test_split(
    world: dict[str, Any],
) -> None:
    man = _draw(world)
    leaked = _manifests(world["tmp"] / "leak", ["L2"], ["L1"])
    with pytest.raises(RetrievalEvalError, match="verifier dev set is dev only"):
        dr.run_threshold(
            man, world["src"], world["cs"], verifier_path=REPO / "configs" / "verifier.yaml",
            runs_dir=world["tmp"] / "runs", manifest_dir=leaked, annotation_dir=world["ann"],
            export=EXPORT, n_resamples=10, reports_dir=world["tmp"] / "reports",
        )  # fmt: skip


def test_a_unit_without_a_cached_score_refuses_the_threshold(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    man = _draw(world)
    _label_all(world, man, ["supported", "not_supported"])
    with pytest.raises(ds.DevsetError, match="no verifier score; run `verify run` first"):
        dr.run_threshold(
            man, world["src"], world["cs"], verifier_path=REPO / "configs" / "verifier.yaml",
            runs_dir=world["tmp"] / "runs", manifest_dir=world["man_dir"],
            annotation_dir=world["ann"], export=EXPORT, n_resamples=10,
            reports_dir=world["tmp"] / "reports",
        )  # fmt: skip


def test_the_cli_commands_exist_and_refuse_a_missing_dev_set(tmp_path: Path) -> None:
    for args in (
        ["verify", "devset", "export", "--devset", "nope", "--rater", "R1"],
        ["verify", "devset", "import", "--devset", "nope", "--rater", "R1"],
        ["verify", "threshold", "--devset", "nope"],
    ):
        res = CliRunner().invoke(app, [*args, "--manifest-dir", str(tmp_path)])
        assert res.exit_code != 0
        assert "no such dev set" in res.output


def test_the_lock_contract_is_shared_with_the_scorer(tmp_path: Path) -> None:
    import crl_bench.evaluation.t4 as t4

    lock = ThresholdLock(
        devset="v1", tau=0.4, grid_step=0.01, verifier_version="v", config_sha256="a" * 64,
        devset_manifest_sha256="b" * 64, labels_sha256="c" * 64, n_units=10, n_supported=5,
        n_not_supported=4, n_unclear=1, bacc_at_tau=0.9, bacc_at_tau_ci=(0.8, 1.0),
        bacc_at_0_5=0.8, bacc_at_0_5_ci=(0.7, 0.9), n_families=5, kappa_r1_r2=None, n_overlap=2,
        labels_r2_sha256=None,
    )  # fmt: skip
    path = tmp_path / "lock.json"
    path.write_text(lock.model_dump_json(indent=2) + "\n")
    assert t4.load_lock(path) == lock  # what the writer wrote, the reader accepts


def test_raters_see_only_opaque_ids_never_unit_ids_cache_keys_or_strata(
    world: dict[str, Any],
) -> None:
    man = _draw(world)
    for rater in ("R1", "R2"):
        pkt, sheet, _ = dr.run_export(
            world["src"], man, world["cs"], rater, annotation_dir=world["ann"],
            is_ignored=lambda _p: True,
        )  # fmt: skip
        seen = pkt.read_text() + sheet.read_text()
        for u in man.units:
            assert u.unit_id not in seen
            assert u.unit_id.split(":")[0] not in seen  # the run cache key
            assert u.stratum not in seen
            assert u.stratum.split("/")[1] not in seen  # the basis
        assert set(re.findall(r"U\d{3}", sheet.read_text())) == {
            r["unit_id"] for r in csv.DictReader(sheet.read_text().splitlines())
        }
    assert set(_opaque(world, man, "R1")) == {"U001", "U002"}
    # R2 sees only the overlap, under its own numbering
    assert set(_opaque(world, man, "R2").values()) == set(man.overlap)


def test_opaque_ids_map_back_on_threshold_import(world: dict[str, Any]) -> None:
    man = _draw(world)
    mapping = _opaque(world, man, "R1")
    assert sorted(mapping.values()) == sorted(u.unit_id for u in man.units)
    assert mapping == _opaque(world, man, "R1")  # stable


def test_the_lock_binds_the_r2_sheet_when_there_is_one(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    man = _draw(world)
    fake = FakeVerifier({}, default=0.0)
    cache = VerifierCache(world["tmp"] / "runs" / "verifier")
    verify_matrix(world["src"].m, world["src"].resolved, world["src"].store,
                  world["src"].contexts, world["cs"], fake, cache,
                  conditions=(Condition.RETRIEVAL,), versions=VERSIONS,
                  cfgs={"fake": _cfg()})  # fmt: skip
    monkeypatch.setattr(dr, "verifier_version", lambda _c: fake.version)
    monkeypatch.setattr(dr, "verifier_config_sha256", lambda _c: fake.config_sha256)
    _label_all(world, man, ["supported", "not_supported"])
    kw: dict[str, Any] = {
        "verifier_path": REPO / "configs" / "verifier.yaml", "runs_dir": world["tmp"] / "runs",
        "manifest_dir": world["man_dir"], "annotation_dir": world["ann"], "export": EXPORT,
        "n_resamples": 20, "reports_dir": world["tmp"] / "reports",
    }  # fmt: skip
    lock, path, _ = dr.run_threshold(man, world["src"], world["cs"], **kw)
    assert lock.labels_r2_sha256 is None
    path.unlink()
    r2 = ds.sheet_path(world["ann"], man.label, "R2")
    ds.write_sheet(r2, sorted(_opaque(world, man, "R2")))
    with r2.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"], r["rule"] = "supported", "V1"
    with r2.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, ["unit_id", "label", "rule"], lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    from crl_bench.hashing import sha256_file

    lock2, _, _ = dr.run_threshold(man, world["src"], world["cs"], **kw)
    assert lock2.labels_r2_sha256 == sha256_file(r2)


def test_extend_refuses_after_a_lock_or_typed_labels_and_v1_needs_200(
    world: dict[str, Any],
) -> None:
    man = _draw(world)
    kw: dict[str, Any] = {"manifest_dir": world["man_dir"], "export": EXPORT,
                          "annotation_dir": world["ann"]}  # fmt: skip
    with pytest.raises(ds.DevsetError, match="needs at least 200"):
        dr.run_sample(world["src"], n=2, devset="v1", **kw)
    ds.lock_path(world["man_dir"], "v1-smoke").write_text("{}")
    with pytest.raises(ds.DevsetError, match="can no longer be extended"):
        dr.run_sample(world["src"], n=2, extend_to=3, devset="v1-smoke", **kw)
    ds.lock_path(world["man_dir"], "v1-smoke").unlink()
    _label_all(world, man, ["supported", "not_supported"])
    with pytest.raises(ds.DevsetError, match="shift the opaque ids"):
        dr.run_sample(world["src"], n=2, extend_to=3, devset="v1-smoke", **kw)


def test_extend_refuses_when_only_r2_has_typed_labels(world: dict[str, Any]) -> None:
    man = _draw(world)
    kw: dict[str, Any] = {"manifest_dir": world["man_dir"], "export": EXPORT,
                          "annotation_dir": world["ann"]}  # fmt: skip
    r2 = ds.sheet_path(world["ann"], "v1-smoke", "R2")
    r2.parent.mkdir(parents=True, exist_ok=True)
    r2.write_text("unit_id,label,rule\nU001,supported,\n")
    del man
    with pytest.raises(ds.DevsetError, match="R2 has typed labels"):
        dr.run_sample(world["src"], n=2, extend_to=3, devset="v1-smoke", **kw)


def test_units_drawn_earlier_count_toward_the_item_cap_even_if_no_longer_candidates() -> None:
    old = [_cand(1, item="L1#d1").unit, _cand(2, item="L1#d1").unit]
    pool = [_cand(i, item="L1#d1") for i in range(10, 14)] + [_cand(20 + i) for i in range(3)]
    more = ds.draw(pool, 5, 1, taken=old)  # the old two are gone from the pool but still count
    assert len(more) == 3
    assert all(c.item_id != "L1#d1" for c in more)
    with pytest.raises(ds.DevsetError, match="only 3 eligible"):
        ds.draw(pool, 6, 1, taken=old)


def test_the_id_shuffle_is_salted_with_a_git_ignored_secret(world: dict[str, Any]) -> None:
    man = _draw(world)
    salt = ds.load_salt(world["ann"], man)
    assert len(salt) == 32
    assert ds.salt_path(world["ann"], "v1-smoke").read_text().strip() == salt
    committed = ds.manifest_path(world["man_dir"], "v1-smoke").read_text()
    assert salt not in committed
    assert man.salt_sha256 in committed
    mapping = ds.opaque_ids(man, "R1", salt)
    assert mapping == ds.opaque_ids(man, "R1", salt)
    # the committed seed alone (or a guessed salt) does not give the mapping: over many units
    # the permutations differ
    big = man.model_copy(update={"units": [
        man.units[0].model_copy(update={"unit_id": f"{i:064x}:a0:c0"}) for i in range(40)
    ]})  # fmt: skip
    assert ds.opaque_ids(big, "R1", salt) != ds.opaque_ids(big, "R1", "")
    assert ds.opaque_ids(big, "R1", salt) != ds.opaque_ids(big, "R1", "0" * 32)
    import subprocess

    assert (
        subprocess.run(  # noqa: S603
            ["git", "-C", str(REPO), "check-ignore", "-q", "annotation/verifier/salt-v1.txt"],  # noqa: S607
            check=False,
        ).returncode
        == 0
    )


def test_a_missing_or_changed_salt_refuses_export_import_and_threshold(
    world: dict[str, Any],
) -> None:
    man = _draw(world)
    path = ds.salt_path(world["ann"], "v1-smoke")
    good = path.read_text()
    kw: dict[str, Any] = {"verifier_path": REPO / "configs" / "verifier.yaml",
                          "runs_dir": world["tmp"] / "runs", "manifest_dir": world["man_dir"],
                          "annotation_dir": world["ann"], "export": EXPORT, "n_resamples": 10,
                          "reports_dir": world["tmp"] / "reports"}  # fmt: skip
    for broken, match in ((None, "no salt"), ("0" * 32 + "\n", "does not match")):
        if broken is None:
            path.unlink()
        else:
            path.write_text(broken)
        with pytest.raises(ds.DevsetError, match=match):
            dr.run_export(world["src"], man, world["cs"], "R1", annotation_dir=world["ann"],
                          is_ignored=lambda _p: True)  # fmt: skip
        with pytest.raises(ds.DevsetError, match=match):
            dr.run_import(man, "R1", world["ann"])
        with pytest.raises(ds.DevsetError, match=match):
            dr.run_threshold(man, world["src"], world["cs"], **kw)
    path.write_text(good)
    assert ds.load_salt(world["ann"], man)


def test_the_salt_path_must_be_ignored(world: dict[str, Any]) -> None:
    from crl_bench.runs.report import UnignoredOutputError

    with pytest.raises(UnignoredOutputError):
        dr.run_sample(
            world["src"],
            n=2,
            devset="v1-smoke",
            manifest_dir=world["man_dir"],
            export=EXPORT,
            annotation_dir=world["ann"],
            is_ignored=lambda _p: False,
        )
    assert not ds.manifest_path(world["man_dir"], "v1-smoke").exists()


def test_a_new_dev_sets_export_never_inherits_another_dev_sets_labels(
    world: dict[str, Any],
) -> None:
    smoke = _draw(world)
    _label_all(world, smoke, ["supported", "not_supported"])
    smoke_sheet = ds.sheet_path(world["ann"], smoke.label, "R1")
    typed = smoke_sheet.read_text()
    assert "supported" in typed
    # a second dev set (another label, its own salt) drawn from the same records
    _, other, _ = dr.run_sample(
        world["src"], n=2, devset="v1-b", manifest_dir=world["man_dir"], export=EXPORT,
        annotation_dir=world["ann"], is_ignored=lambda _p: True,
    )  # fmt: skip
    assert other.label == "v1-b"
    _, sheet, _ = dr.run_export(
        world["src"], other, world["cs"], "R1", annotation_dir=world["ann"],
        is_ignored=lambda _p: True,
    )  # fmt: skip
    assert sheet != smoke_sheet
    assert ds.sheet_path(world["ann"], "v1-b", "R1") == sheet
    rows = list(csv.DictReader(sheet.read_text().splitlines()))
    assert len(rows) == 2
    assert {r["label"] for r in rows} == {""}  # blank: nothing carried over
    assert smoke_sheet.read_text() == typed  # and the first sheet is untouched
    assert ds.packet_path(world["ann"], "v1-b", "R1") != ds.packet_path(
        world["ann"], "v1-smoke", "R1"
    )
    with pytest.raises(ds.DevsetError, match="without a valid label"):
        dr.run_import(other, "R1", world["ann"])
