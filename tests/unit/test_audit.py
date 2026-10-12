"""The 60-plan audit: sampling, blinding, sheets, import and the report (synthetic test split)."""

from __future__ import annotations

import csv
import itertools
import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import crl_bench.evaluation.audit_run as ar
from crl_bench.cli import app
from crl_bench.evaluation import audit as au
from crl_bench.evaluation.agreement import cohen_kappa
from crl_bench.evaluation.score import ScoreError
from crl_bench.hashing import sha256_file
from crl_bench.retrieval import ChunkStore
from crl_bench.runs.matrix import ResolvedLetters
from crl_bench.schemas import Condition, Task, ThresholdLock
from crl_bench.verification.base import FakeVerifier
from crl_bench.verification.run import verify_matrix
from crl_bench.verification.support import VerifierCache
from tests.unit.test_execute import _cfg
from tests.unit.test_verify_run import VERSIONS, _setup, _t4_reply

REPO = Path(__file__).resolve().parents[2]


def _c(i: int, model: str, cond: str, fam: str | None = None) -> au.AuditCandidate:
    return au.AuditCandidate(
        cache_key=f"{i:064x}", model=model, condition=cond, item_id=f"L{i}#g1",
        letter_id=f"L{i}", family_id=fam or f"fam{i}", n_actions=2,
    )  # fmt: skip


def _pool() -> list[au.AuditCandidate]:
    out: list[au.AuditCandidate] = []
    for m in ("m1", "m2"):
        for cond in ("retrieval", "oracle"):
            base = len(out) * 100
            out += [_c(base + i, m, cond) for i in range(20)]
    return out


# --- drawing ---------------------------------------------------------------------------------


def test_equal_allocation_with_caps_redistributes_a_short_stratum() -> None:
    assert au._equal_quota({"a": 20, "b": 20, "c": 20, "d": 20}, 60) == dict.fromkeys("abcd", 15)
    assert au._equal_quota({"a": 20, "b": 4, "c": 20, "d": 20}, 60) == {
        "a": 19, "b": 4, "c": 19, "d": 18,
    }  # fmt: skip
    with pytest.raises(au.AuditError, match="only 10 eligible"):
        au._equal_quota({"a": 5, "b": 5}, 60)


def test_the_draw_is_seeded_equal_per_stratum_and_one_plan_per_family_first() -> None:
    ids, dbl = au.draw_audit(_pool(), 60, 20, 20261013)
    assert sorted(ids) == [f"audit-{i:02d}" for i in range(1, 61)]
    per: dict[str, int] = {}
    for c in ids.values():
        per[c.stratum] = per.get(c.stratum, 0) + 1
    assert per == {"m1/oracle": 15, "m1/retrieval": 15, "m2/oracle": 15, "m2/retrieval": 15}
    again, dbl2 = au.draw_audit(list(reversed(_pool())), 60, 20, 20261013)
    assert {a: c.cache_key for a, c in ids.items()} == {a: c.cache_key for a, c in again.items()}
    assert dbl == dbl2
    other, _ = au.draw_audit(_pool(), 60, 20, 1)
    assert {a: c.cache_key for a, c in ids.items()} != {a: c.cache_key for a, c in other.items()}
    # the double list: 20 plans, 5 per stratum
    assert len(dbl) == 20
    assert {sum(ids[a].stratum == s for a in dbl) for s in per} == {5}


def test_a_family_repeats_only_after_every_family_has_had_a_plan() -> None:
    pool = [_c(i, "m", "retrieval", fam=f"f{i % 3}") for i in range(12)]  # 3 families x 4
    chosen = au._one_per_family(pool, 3, "s")
    assert {c.family_id for c in chosen} == {"f0", "f1", "f2"}
    four = au._one_per_family(pool, 4, "s")
    assert (
        sorted(c.family_id for c in four).count("f0")
        + sorted(c.family_id for c in four).count("f1")
        + sorted(c.family_id for c in four).count("f2")
        == 4
    )
    assert len({c.family_id for c in four}) == 3
    with pytest.raises(au.AuditError, match="not enough"):
        au._one_per_family(pool, 13, "s")


def test_audit_ids_do_not_follow_the_strata() -> None:
    ids, _ = au.draw_audit(_pool(), 60, 20, 20261013)
    first_half = [ids[a].stratum for a in sorted(ids)[:30]]
    assert len(set(first_half)) == 4  # a shuffle across strata, not blocks of one stratum


def test_display_order_is_per_plan_seeded_and_does_not_pin_a_position() -> None:
    passages = [f"p{i}" for i in range(8)]
    assert au.display_permutation(passages, 1, "audit-01") == au.display_permutation(
        passages, 1, "audit-01"
    )
    positions = {
        au.display_permutation(passages, 1, f"audit-{i:02d}").index("p7") for i in range(60)
    }
    assert len(positions) >= 5  # an inserted gold passage is not always last
    assert sorted(au.display_permutation(passages, 1, "audit-02")) == sorted(passages)


def test_kappa_on_hand_data() -> None:
    pairs = [("yes", "yes"), ("yes", "no"), ("no", "no"), ("no", "no")]
    k = cohen_kappa(pairs)
    # observed 3/4; chance (2*1 + 2*3)/16 = 0.5; kappa (0.75 - 0.5) / 0.5
    assert k.kappa == pytest.approx(0.5)
    bacc, kappa = au.bacc_and_kappa([(True, True), (True, False), (False, False), (False, False)])
    assert bacc == pytest.approx((0.5 + 1.0) / 2)
    assert kappa == pytest.approx(0.5)


def test_sheets_keep_typed_answers_and_validation_catches_gaps(tmp_path: Path) -> None:
    path = tmp_path / "plans.csv"
    au.write_sheet(path, au.PLAN_COLUMNS, [("audit-02",), ("audit-01",)], 1)
    rows = list(csv.DictReader(path.read_text().splitlines()))
    assert [r["audit_id"] for r in rows] == ["audit-01", "audit-02"]
    rows[0].update(addresses="yes", correct_under_cited="partly", actionable="no")
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, au.PLAN_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    au.write_sheet(path, au.PLAN_COLUMNS, [("audit-01",), ("audit-02",)], 1)
    got = au.read_sheet(path, au.PLAN_COLUMNS)
    assert got[0]["addresses"] == "yes"
    assert got[1]["addresses"] == ""
    with pytest.raises(au.AuditError, match="outside yes, partly, no"):
        au.validate_plans(got, ["audit-01", "audit-02"], "R1")
    full = [
        dict.fromkeys(au.PLAN_COLUMNS, "yes") | {"audit_id": a} for a in ("audit-01", "audit-02")
    ]
    au.validate_plans(full, ["audit-01", "audit-02"], "R1")
    with pytest.raises(au.AuditError, match=r"1 plan\(s\) missing"):
        au.validate_plans(full[:1], ["audit-01", "audit-02"], "R1")
    with pytest.raises(au.AuditError, match="1 unexpected"):
        au.validate_plans(full, ["audit-01"], "R2")
    acts = [{"audit_id": "audit-01", "action_idx": "0", "unsupported_claim": "true",
             "incorrect_claim": "false"}]  # fmt: skip
    au.validate_actions(acts, [("audit-01", 0)], "R1")
    with pytest.raises(au.AuditError, match="missing"):
        au.validate_actions(acts, [("audit-01", 0), ("audit-01", 1)], "R1")
    bad = [{**acts[0], "incorrect_claim": "maybe"}]
    with pytest.raises(au.AuditError, match="outside true/false"):
        au.validate_actions(bad, [("audit-01", 0)], "R1")


# --- end to end on a synthetic test split -----------------------------------------------------


def _lock(tmp: Path, verifier: FakeVerifier | None = None, **kw: Any) -> tuple[ThresholdLock, Path]:
    man = tmp / "man"
    man.mkdir(exist_ok=True)
    dev = man / "verifier-devset-v1.json"
    dev.write_text("{}")
    base: dict[str, Any] = {
        "devset": "v1", "tau": 0.5, "grid_step": 0.01,
        "verifier_version": verifier.version if verifier else "v",
        "config_sha256": verifier.config_sha256 if verifier else "a" * 64,
        "devset_manifest_sha256": sha256_file(dev), "labels_sha256": "c" * 64,
        "labels_r2_sha256": None, "n_units": 200, "n_supported": 100, "n_not_supported": 100,
        "n_unclear": 0, "bacc_at_tau": 0.9, "bacc_at_tau_ci": (0.8, 1.0), "bacc_at_0_5": 0.9,
        "bacc_at_0_5_ci": (0.8, 1.0), "n_families": 20, "kappa_r1_r2": None, "n_overlap": 40,
    }  # fmt: skip
    lock = ThresholdLock.model_validate({**base, **kw})
    path = tmp / "lock.json"
    path.write_text(lock.model_dump_json(indent=2) + "\n")
    return lock, path


@pytest.fixture
def world(tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]) -> dict[str, Any]:
    cs, bundle = store_and_bundle
    m, store, resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(bundle.passage_ids[0]))
    fake = FakeVerifier({}, default=0.9)
    verify_matrix(m, resolved, store, ctx, cs, fake, VerifierCache(tmp_path / "runs" / "verifier"),
                  conditions=(Condition.RETRIEVAL,), versions=VERSIONS,
                  cfgs={"fake": _cfg()})  # fmt: skip
    lock, lock_file = _lock(tmp_path, fake)
    from crl_bench.prompts import load_prompt

    rows = [
        (r.cache_key, "fake", "retrieval", r.key.item_id, r)
        for r in sorted(store.cache.iter_records(), key=lambda r: r.cache_key)
        if r.key.task is Task.T4_REMEDIATION and r.key.condition is Condition.RETRIEVAL
        and r.key.trial_id == 0
    ]  # fmt: skip
    src = ar.AuditSource(
        m.model_copy(update={"models": ["fake"], "split": "test"}), resolved, store, ctx,
        {"fake": VERSIONS["fake"]}, load_prompt(m.prompts.T1).sha256, {"L1": "fam"}, lock,
        "d" * 64, rows,
    )  # fmt: skip
    return {"src": src, "cs": cs, "tmp": tmp_path, "man": tmp_path / "audit_man",
            "ann": tmp_path / "annotation", "lock": lock, "lock_file": lock_file}  # fmt: skip


def _sample(w: dict[str, Any], n: int = 1, double: int = 1) -> au.AuditManifest:
    (w["man"]).mkdir(exist_ok=True)
    return ar.run_sample(w["src"], n=n, double=double, seed=5, manifest_dir=w["man"],
                         annotation_dir=w["ann"], is_ignored=lambda _p: True)  # fmt: skip


def test_sample_freezes_a_key_and_a_manifest_that_does_not_link_ids_to_strata(
    world: dict[str, Any],
) -> None:
    man = _sample(world)
    assert (man.n, man.n_double) == (1, 1)
    committed = au.manifest_path(world["man"]).read_text()
    raw = json.loads(committed)
    key = au.AuditKey.model_validate_json(au.key_path(world["ann"]).read_text())
    (entry,) = key.entries.values()
    # nothing but the aggregate strata counts names a model or condition; no cache key, no letter
    rest = json.dumps({k: v for k, v in raw.items() if k != "strata_counts"})
    for secret in (entry.model, entry.condition, entry.cache_key, entry.letter_id, entry.family_id):
        assert secret not in rest
    assert raw["strata_counts"] == {"fake/retrieval": 1}
    assert man.key_sha256 == sha256_file(au.key_path(world["ann"]))
    with pytest.raises(au.AuditError, match="second draw refuses"):
        _sample(world)


def test_the_key_must_be_written_to_an_ignored_path(world: dict[str, Any]) -> None:
    from crl_bench.runs.report import UnignoredOutputError

    world["man"].mkdir(exist_ok=True)
    with pytest.raises(UnignoredOutputError):
        ar.run_sample(world["src"], n=1, double=1, seed=5, manifest_dir=world["man"],
                      annotation_dir=world["ann"], is_ignored=lambda _p: False)  # fmt: skip
    assert not au.manifest_path(world["man"]).exists()
    import subprocess

    assert (
        subprocess.run(  # noqa: S603
            ["git", "-C", str(REPO), "check-ignore", "-q", "annotation/audit/key-v1.json"],  # noqa: S607
            check=False,
        ).returncode
        == 0
    )


def _fill(path: Path, columns: tuple[str, ...], values: dict[str, str]) -> None:
    rows = list(csv.DictReader(path.read_text().splitlines()))
    for r in rows:
        r.update(values)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _export_and_rate(w: dict[str, Any], man: au.AuditManifest, rater: str) -> Path:
    key = au.load_key(au.key_path(w["ann"]), man)
    pkt, _ = ar.run_export(man, key, w["src"], w["cs"], rater, annotation_dir=w["ann"],
                           is_ignored=lambda _p: True)  # fmt: skip
    _fill(au.plans_sheet(w["ann"], rater), au.PLAN_COLUMNS,
          {"addresses": "yes", "correct_under_cited": "partly", "actionable": "no"})  # fmt: skip
    _fill(au.actions_sheet(w["ann"], rater), au.ACTION_COLUMNS,
          {"unsupported_claim": "false", "incorrect_claim": "false"})  # fmt: skip
    return pkt


def test_the_packet_has_no_model_condition_trial_stratum_or_verifier_flag(
    world: dict[str, Any],
) -> None:
    man = _sample(world)
    key = au.load_key(au.key_path(world["ann"]), man)
    pkt, count = ar.run_export(man, key, world["src"], world["cs"], "R1",
                               annotation_dir=world["ann"], is_ignored=lambda _p: True)  # fmt: skip
    assert count == 1
    text = pkt.read_text()
    low = text.lower().replace("model_inference", "")  # an action basis, part of the plan
    for word in ("model", "condition", "trial", "stratum", "retrieval", "oracle", "closed",
                 "verifier", "fake", "score", "supported by"):  # fmt: skip
        assert word not in low, word
    assert "## audit-1" in text or "## audit-01" in text
    (entry,) = key.entries.values()
    assert entry.cache_key not in text
    assert "FDA requests:" in text
    assert "[0] Submit the report." in text
    passages = re.findall(r"^\[(g-[^\]]+)\] ", text, flags=re.M)
    assert len(passages) == len(set(passages)) >= 1  # the same layout for every condition
    sheets = (
        au.plans_sheet(world["ann"], "R1").read_text()
        + au.actions_sheet(world["ann"], "R1").read_text()
    )
    assert entry.cache_key not in sheets
    assert "retrieval" not in sheets


def test_import_checks_sheets_the_r2_list_and_the_key_sha(world: dict[str, Any]) -> None:
    man = _sample(world)
    _export_and_rate(world, man, "R1")
    key = au.load_key(au.key_path(world["ann"]), man)
    assert ar.run_import(man, key, "R1", world["ann"]) == {"plans": 1, "actions": 2}
    _export_and_rate(world, man, "R2")
    assert ar.run_import(man, key, "R2", world["ann"]) == {"plans": 1, "actions": 2}
    # R2 holding a plan outside the double list is refused
    other = man.model_copy(update={"double": ["audit-99"]})
    with pytest.raises(au.AuditError, match="unexpected"):
        ar.run_import(other, key, "R2", world["ann"])
    # a tampered key no longer matches the manifest's sha
    kp = au.key_path(world["ann"])
    kp.write_text(kp.read_text().replace('"fake"', '"other"'))
    with pytest.raises(au.AuditError, match="key sha256"):
        au.load_key(kp, man)


def test_the_report_unblinds_validates_the_verifier_and_stays_text_free(
    world: dict[str, Any],
) -> None:
    man = _sample(world)
    _export_and_rate(world, man, "R1")
    _export_and_rate(world, man, "R2")
    key = au.load_key(au.key_path(world["ann"]), man)
    out = ar.run_report(
        man, key, world["src"], world["cs"], annotation_dir=world["ann"],
        runs_dir=world["tmp"] / "runs", n_resamples=30, out_path=world["tmp"] / "audit.md",
        is_ignored=lambda _p: True,
    )  # fmt: skip
    text = out.read_text()
    assert "fake/retrieval" in text  # unblinded here, after the key
    assert "Run it." not in text
    assert "Cohen's kappa" in text
    assert "| 0.5 (locked) |" in text
    assert "never changed by the audit" in text
    assert "NOT EVALUATED" not in text
    assert text == ar.run_report(
        man, key, world["src"], world["cs"], annotation_dir=world["ann"],
        runs_dir=world["tmp"] / "runs", n_resamples=30, out_path=world["tmp"] / "audit2.md",
        is_ignored=lambda _p: True,
    ).read_text()  # fmt: skip
    from crl_bench.runs.report import UnignoredOutputError

    with pytest.raises(UnignoredOutputError):
        ar.run_report(man, key, world["src"], world["cs"], annotation_dir=world["ann"],
                      runs_dir=world["tmp"] / "runs", n_resamples=10,
                      out_path=world["tmp"] / "x.md", is_ignored=lambda _p: False)  # fmt: skip


# --- gates -----------------------------------------------------------------------------------


def test_audit_sample_is_refused_without_c2(tmp_path: Path) -> None:
    res = CliRunner().invoke(app, ["audit", "sample", "--matrix", "test-t4",
                                   "--manifest-dir", str(tmp_path)])  # fmt: skip
    assert res.exit_code != 0
    assert "refused" in res.output


def _load(tmp: Path, lock: Path, monkeypatch: pytest.MonkeyPatch, matrix: str = "test-t4") -> Any:
    monkeypatch.setattr(ar, "resolve_letters", lambda *a, **k: ResolvedLetters([], []))
    monkeypatch.setattr(ar, "require_default_inputs", lambda *a, **k: None)
    man = tmp / "m"
    man.mkdir(exist_ok=True)
    return ar.load_audit_source(
        matrix=matrix, lock=lock, matrix_path=REPO / "configs" / "runs.yaml", runs_dir=tmp,
        manifest_dir=man, gold_dir=tmp, contexts_dir=tmp,
        export="2026-10-05", tag_exists=lambda _t: True, cfgs={"fake": _cfg()}
    )  # fmt: skip


def test_audit_sample_needs_the_release_lock_after_c2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ScoreError, match="unreadable threshold lock"):
        _load(tmp_path, tmp_path / "nope.json", monkeypatch)
    _, smoke = _lock(tmp_path, devset="v1-smoke")
    with pytest.raises(ScoreError, match="full dev set v1"):
        _load(tmp_path, smoke, monkeypatch)


def test_a_dev_matrix_cannot_be_audited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, lock = _lock(tmp_path)
    with pytest.raises(au.AuditError, match="test split"):
        _load(tmp_path, lock, monkeypatch, matrix="smoke-dev-t4")


def test_the_audit_cli_commands_refuse_a_missing_draw(tmp_path: Path) -> None:
    for args in (["audit", "import", "--rater", "R1"], ["audit", "report"]):
        res = CliRunner().invoke(app, [*args, "--manifest-dir", str(tmp_path)])
        assert res.exit_code != 0
        assert "no audit draw" in res.output


def test_export_import_and_report_refuse_another_lock_than_the_draw(
    world: dict[str, Any],
) -> None:
    man = _sample(world)
    assert man.lock_sha256 == "d" * 64
    with pytest.raises(au.AuditError, match="differs from the one the audit was drawn under"):
        ar.require_same_lock(man, world["lock_file"])
    same = man.model_copy(update={"lock_sha256": sha256_file(world["lock_file"])})
    ar.require_same_lock(same, world["lock_file"])
    other = world["tmp"] / "other-lock.json"
    other.write_text(world["lock_file"].read_text() + " ")
    with pytest.raises(au.AuditError, match="differs"):
        ar.require_same_lock(same, other)


def _key(items: list[str]) -> au.AuditKey:
    return au.AuditKey(
        entries={
            f"audit-{i:02d}": au.KeyEntry(
                cache_key=f"{i:064x}", model="m", condition="retrieval", item_id=it,
                letter_id="L", family_id="f", n_actions=1,
            )
            for i, it in enumerate(items, 1)
        }
    )  # fmt: skip


def test_the_packet_order_separates_plans_of_one_item_deterministically() -> None:
    items = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"]
    key = _key(items)
    ids = sorted(key.entries)
    order = au.packet_order(ids, key, 20261013)
    assert sorted(order) == ids
    assert all(
        key.entries[x].item_id != key.entries[y].item_id for x, y in itertools.pairwise(order)
    )
    assert order == au.packet_order(list(reversed(ids)), key, 20261013)
    # impossible case: one item only; the order is still a full, deterministic permutation
    same = _key(["a"] * 5)
    assert au.packet_order(sorted(same.entries), same, 1) == sorted(same.entries)
    # a majority item cannot be separated; the best attempt is returned, not an error
    heavy = _key(["a"] * 4 + ["b"])
    assert sorted(au.packet_order(sorted(heavy.entries), heavy, 1)) == sorted(heavy.entries)


def test_the_packet_header_and_the_report_say_what_raters_and_readers_need(
    world: dict[str, Any],
) -> None:
    man = _sample(world)
    pkt = _export_and_rate(world, man, "R1")
    assert "rate each plan on its own" in pkt.read_text()
    text = ar.run_report(
        man, au.load_key(au.key_path(world["ann"]), man), world["src"], world["cs"],
        annotation_dir=world["ann"], runs_dir=world["tmp"] / "runs", n_resamples=10,
        out_path=world["tmp"] / "a.md", is_ignored=lambda _p: True,
    ).read_text()  # fmt: skip
    assert "against R1 flags" in text


def test_the_audit_export_cli_refuses_a_lock_other_than_the_one_the_audit_was_drawn_under(
    world: dict[str, Any],
) -> None:
    _sample(world)
    other = world["tmp"] / "other-lock.json"
    other.write_text(world["lock_file"].read_text() + " ")
    for cmd in ("export", "report"):
        args = ["audit", cmd, "--threshold-lock", str(other), "--manifest-dir", str(world["man"]),
                "--annotation-dir", str(world["ann"])]  # fmt: skip
        if cmd == "export":
            args += ["--rater", "R1"]
        res = CliRunner().invoke(app, args)
        assert res.exit_code != 0, cmd
        assert "differs from the one the audit was drawn under" in res.output


def test_audit_import_is_c2_gated_like_the_other_audit_commands(world: dict[str, Any]) -> None:
    _sample(world)
    mp = au.manifest_path(world["man"])
    mp.write_text(mp.read_text().replace('"matrix": "t"', '"matrix": "test-t4"'))
    res = CliRunner().invoke(
        app,
        ["audit", "import", "--rater", "R1", "--manifest-dir", str(world["man"]),
         "--annotation-dir", str(world["ann"])],
    )  # fmt: skip
    assert res.exit_code != 0
    assert "refused" in res.output  # the default inputs rule of the C2 gate, before any sheet
