from __future__ import annotations

import io
import itertools
import json
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import date
from email.message import Message
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any

import pytest

from crl_bench.catalogs.ecfr import EcfrClient, EcfrHistory
from crl_bench.corpus.fetch import (
    CorpusSelectionError,
    DocSelection,
    fetch_corpus,
    gold_guidance_targets,
    select_documents,
    sources_paths,
)
from crl_bench.corpus.ich_dates import IchChains, IchDate, IchDatesError, ich_validity
from crl_bench.hashing import sha256_bytes
from crl_bench.ingest.download import (
    CheckedRedirectHandler,
    DownloadError,
    ShaMismatchError,
)
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.references.resolve import Catalogs
from crl_bench.schemas import (
    GoldLetter,
    GuidanceRecord,
    IchRecord,
    LetterReference,
    RetrievalConfig,
)

CDER = "Center for Drug Evaluation and Research"
CBER = "Center for Biologics Evaluation and Research"
CDRH = "Center for Devices and Radiological Health"
OFFICE = "Office of the Commissioner"
GUIDANCE_HOST = "https://www.fda.gov/media"


def pdf(tag: str) -> bytes:
    return b"%PDF-1.7\n" + tag.encode() * 20


def _guid(
    gid: str, center: str, n: int | None, issued: str | None = "2020-01-01"
) -> GuidanceRecord:
    return GuidanceRecord(
        guidance_id=gid,
        title=gid,
        status="final",
        issue_date=date.fromisoformat(issued) if issued else None,
        docket=None,
        center=[center],
        office=[],
        communication_type=None,
        page_url=f"https://www.fda.gov/{gid}",
        pdf_url=f"{GUIDANCE_HOST}/{n}/download" if n else None,
    )


def _ich(code: str, version: str | None, name: str) -> IchRecord:
    return IchRecord(
        code=code,
        family="E",
        title=code,
        version=version,
        pdf_url=f"https://database.ich.org/sites/default/files/{name}",
        pdf_sha256=sha256_bytes(pdf(name)),
        verified=True,
    )


GUIDANCE = [
    _guid("g-cder-1", CDER, 1),
    _guid("g-cder-2", CDER, 2),
    _guid("g-cder-undated", CDER, 3, issued=None),
    _guid("g-cber-4", CBER, 4),
    _guid("g-cdrh-cited", CDRH, 5),
    _guid("g-cdrh-other", CDRH, 6),
    _guid("g-office-nopdf", OFFICE, None),
]
ICH = [
    _ich("E1", None, "E1_Guideline.pdf"),
    _ich("E6(R2)", "R2", "E6_R2.pdf"),
    _ich("E6(R3)", "R3", "E6_R3.pdf"),
]


def _d(day: str) -> IchDate:
    return IchDate(date=date.fromisoformat(day), source="page1", page=1, milestone="step4")


DATES = {"E1": _d("1994-10-27"), "E6(R2)": _d("2016-11-09"), "E6(R3)": _d("2025-01-06")}
CHAINS = IchChains(chains=[["E6(R2)", "E6(R3)"]], addenda=[])


def _select(*args: Any, **kw: Any) -> list[DocSelection]:
    kw.setdefault("ich_dates", DATES)
    kw.setdefault("ich_chains", CHAINS)
    return select_documents(*args, **kw)


def _versions(items: list[tuple[str, str, bool]]) -> bytes:
    rows = [
        {"date": d, "identifier": i, "removed": r, "type": "section", "part": i.split(".")[0]}
        for i, d, r in items
    ]
    return json.dumps({"content_versions": rows}).encode()


def _catalogs(tmp_path: Path) -> Catalogs:
    cache = tmp_path / "catalog" / "ecfr"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "versions-title-21-part-314.json").write_bytes(
        _versions(
            [
                ("314.50", "2016-12-23", False),
                ("314.50", "2019-01-01", False),
                ("314.50", "2019-01-01", False),  # eCFR lists one row per issue of an amendment
                ("314.99", "2016-12-23", False),
                ("314.99", "2020-01-01", True),
            ]
        )
    )

    def offline(url: str, headers: Mapping[str, str]) -> Any:
        raise AssertionError(url)

    history = EcfrHistory(EcfrClient(tmp_path / "catalog", offline), parts=(314,))
    return Catalogs(list(GUIDANCE), history, list(ICH))


def _ref(kind: str, targets: list[str]) -> LetterReference:
    return LetterReference.model_validate(
        {
            "ref": {"kind": kind, "span": {"start": 0, "end": 3}, "raw": "abc"},
            "status": "resolved",
            "targets": targets,
            "reason": "r",
            "letter_id": "crl-x",
        }
    )


REFS = [
    _ref("fda_guidance", ["g-cdrh-cited"]),
    _ref("fda_guidance", ["g-office-nopdf"]),
    _ref("cfr", ["21 CFR 314.50"]),
]


def _cfg(profile: str = "full", total: int = 3) -> RetrievalConfig:
    return RetrievalConfig.model_validate(
        {"corpus": {"profile": profile, "guidance_total": total, "distractor_seed": 7}}
    )


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def __call__(self) -> float:
        return self.now


class Server:
    """Fake upstream. ``script[url]`` is a list of replies consumed in order (last repeats)."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.calls: list[tuple[str, float]] = []
        self.script: dict[str, list[Any]] = {}
        self.interrupt_after: int | None = None

    def serve(self, url: str, *replies: Any) -> None:
        self.script[url] = list(replies)

    def __call__(self, url: str, headers: Mapping[str, str] | None = None) -> Any:
        self.calls.append((url, self.clock.now))
        if self.interrupt_after is not None and len(self.calls) > self.interrupt_after:
            raise KeyboardInterrupt
        replies = self.script[url]
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return self._open(reply)

    @contextmanager
    def _open(self, body: bytes) -> Iterator[IO[bytes]]:
        yield io.BytesIO(body)


def _http_error(url: str, code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(url, code, "x", headers, None)


def _world(tmp_path: Path) -> tuple[Server, Clock, list[DocSelection]]:
    clock = Clock()
    server = Server(clock)
    selection = _select(_catalogs(tmp_path), REFS, _cfg())
    for doc in selection:
        if doc.url is None:
            continue
        server.serve(doc.url, pdf(doc.doc_id) if doc.kind != "ich" else _ich_body(doc))
    return server, clock, selection


def _ich_body(doc: DocSelection) -> bytes:
    name = (doc.url or "").rsplit("/", 1)[1]
    return pdf(name)


def _run(
    tmp_path: Path, selection: list[DocSelection], server: Server, clock: Clock, **kw: Any
) -> Any:
    return fetch_corpus(
        selection,
        tmp_path / "raw",
        server,
        manifest_dir=tmp_path / "manifests",
        sleep=clock.sleep,
        clock=clock,
        **kw,
    )


def _guidance_calls(server: Server) -> list[tuple[str, float]]:
    return [c for c in server.calls if c[0].startswith(GUIDANCE_HOST)]


# ---- selection -------------------------------------------------------------------------------


def test_selection_is_deterministic_and_covers_cited(tmp_path: Path) -> None:
    cat = _catalogs(tmp_path)
    a = _select(cat, REFS, _cfg("focused"))
    b = _select(cat, list(reversed(REFS)), _cfg("focused"))
    assert a == b
    ids = {d.source_id: d for d in a}
    assert ids["g-cdrh-cited"].reason == "cited"  # from a non-CDER/CBER center
    assert ids["g-office-nopdf"].url is None
    assert ids["g-office-nopdf"].reason == "cited"
    assert len({d.doc_id for d in a}) == len(a)


def test_full_profile_takes_every_cder_cber_pdf_and_focused_samples(tmp_path: Path) -> None:
    cat = _catalogs(tmp_path)
    full = {d.source_id: d.reason for d in _select(cat, REFS, _cfg("full"))}
    assert {k for k, v in full.items() if v == "distractor"} == {
        "g-cder-1",
        "g-cder-2",
        "g-cder-undated",
        "g-cber-4",
    }
    assert "g-cdrh-other" not in full  # not CDER/CBER and not cited
    focused = {d.source_id for d in _select(cat, REFS, _cfg("focused", total=3))}
    # total 3 = the one cited PDF + 2 seeded distractors; undated documents are not eligible
    assert len(focused & {"g-cder-1", "g-cder-2", "g-cber-4"}) == 2
    assert "g-cder-undated" not in focused
    assert focused == {d.source_id for d in _select(cat, REFS, _cfg("focused", total=3))}


def test_gold_targets_and_unknown_targets(tmp_path: Path) -> None:
    cat = _catalogs(tmp_path)
    sel = _select(cat, [], _cfg("focused", total=0), gold_targets=["g-cdrh-other"])
    assert [(d.source_id, d.reason) for d in sel if d.kind == "fda_guidance"] == [
        ("g-cdrh-other", "gold")
    ]
    with pytest.raises(CorpusSelectionError, match="not in the catalog"):
        _select(cat, [_ref("fda_guidance", ["nope"])], _cfg())


def test_ich_keeps_every_revision_with_chain_windows(tmp_path: Path) -> None:
    sel = {d.source_id: d for d in _select(_catalogs(tmp_path), REFS, _cfg()) if d.kind == "ich"}
    assert sorted(sel) == ["E1", "E6(R2)", "E6(R3)"]
    assert (sel["E6(R2)"].valid_from, sel["E6(R2)"].valid_to) == (
        date(2016, 11, 9),
        date(2025, 1, 6),
    )
    assert (sel["E6(R3)"].valid_from, sel["E6(R3)"].valid_to) == (date(2025, 1, 6), None)
    assert sel["E1"].valid_to is None


def _chains(chains: list[list[str]], addenda: list[str] | None = None) -> IchChains:
    return IchChains(chains=chains, addenda=addenda or [])


def test_ich_validity_refuses_undated_misordered_and_loose() -> None:
    with pytest.raises(IchDatesError, match="without a date"):
        ich_validity(["E1", "Q9"], DATES, CHAINS)
    swapped = {**DATES, "E6(R2)": _d("2026-01-01")}  # older revision dated after its successor
    with pytest.raises(IchDatesError, match="strictly increasing"):
        ich_validity(["E6(R2)", "E6(R3)"], swapped, CHAINS)
    with pytest.raises(IchDatesError, match="neither chained nor addenda"):
        ich_validity(["E6(R2)", "E6(R3)"], DATES, _chains([]))
    with pytest.raises(IchDatesError, match="more than one chain"):
        ich_validity(["E6(R2)"], DATES, _chains([["E6(R2)", "E6(R3)"], ["E6(R2)", "E6(R3)"]]))
    with pytest.raises(IchDatesError, match="mixes guidelines"):
        ich_validity(["E1"], DATES, _chains([["E1", "E6(R3)"]]))


def test_ich_addendum_supersedes_nothing_and_windows_are_exclusive() -> None:
    dates = {"E9": _d("1998-02-05"), "E9(R1)": _d("2019-11-20"), **DATES}
    v = ich_validity(
        ["E9", "E9(R1)", "E6(R2)", "E6(R3)"], dates, _chains([["E6(R2)", "E6(R3)"]], ["E9(R1)"])
    )
    assert v["E9"] == (date(1998, 2, 5), None)  # the parent stays valid beside its addendum
    assert v["E9(R1)"] == (date(2019, 11, 20), None)
    old, new = v["E6(R2)"], v["E6(R3)"]
    assert old[1] == new[0]  # one revision eligible on any day: [from, to) tiles the chain
    with pytest.raises(IchDatesError, match="outside the"):  # a loose original beside a chain
        ich_validity(["E6", "E6(R2)", "E6(R3)"], {**dates, "E6": _d("1996-05-01")}, CHAINS)


def test_cfr_versions_close_valid_to_and_removed(tmp_path: Path) -> None:
    sel = {
        (d.source_id, d.version): d
        for d in _select(_catalogs(tmp_path), REFS, _cfg())
        if d.kind == "cfr"
    }
    assert sel[("314.50", "2016-12-23")].valid_to == date(2019, 1, 1)
    assert sel[("314.50", "2019-01-01")].valid_to is None
    assert sel[("314.99", "2016-12-23")].valid_to == date(2020, 1, 1)
    assert sel[("314.99", "2020-01-01")].removed


# ---- fetch -----------------------------------------------------------------------------------


def _serve_ecfr(server: Server, selection: list[DocSelection]) -> None:
    for d in selection:
        if d.kind == "cfr" and not d.removed:
            assert d.url is not None
            server.serve(d.url, b"<DIV8 N='" + d.source_id.encode() + b"'/>" + d.version.encode())


def test_fetch_freezes_manifest_and_rerun_makes_no_requests(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    first = _run(tmp_path, selection, server, clock)
    assert first.complete
    assert first.manifest_path is not None
    assert first.reused == 0
    assert first.fetched == 3 + 3 + 5
    assert first.removed == 1
    assert first.missing == [("g-office-nopdf", "no pdf_url in the catalog")]
    rows = [json.loads(x) for x in first.manifest_path.read_text().splitlines()]
    assert len(rows) == len(selection)
    by = {r["doc_id"]: r for r in rows}
    row = by["fdag-g-cder-1"]
    assert row["sha256"] == sha256_bytes(
        (tmp_path / "raw/fda-guidance/pdfs/g-cder-1.pdf").read_bytes()
    )
    assert row["url"].startswith(GUIDANCE_HOST)
    assert row["bytes"] > 0
    assert by["fdag-g-office-nopdf"]["status"] == "missing"
    manifest_before = first.manifest_path.read_bytes()

    server.calls.clear()
    second = _run(tmp_path, selection, server, clock)
    assert second.requests == 0
    assert server.calls == []
    assert second.fetched == 0
    assert second.reused == first.fetched
    assert second.manifest_path is not None
    assert second.manifest_path.read_bytes() == manifest_before


def test_resume_after_interrupt_refetches_nothing_that_matches(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    n_cfr = sum(d.kind == "cfr" and not d.removed for d in selection)
    server.interrupt_after = n_cfr + 3 + 2  # cfr + all ICH + two guidance PDFs, then Ctrl-C
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, selection, server, clock)
    assert not sources_paths(tmp_path / "manifests", "v1")[0].exists()
    done = {c[0] for c in server.calls[:-1]}  # the last call is the interrupted one

    server.interrupt_after = None
    server.calls.clear()
    res = _run(tmp_path, selection, server, clock)
    assert res.complete
    assert not done & {c[0] for c in server.calls}  # nothing already matching is fetched again
    assert len(server.calls) == 3  # the three guidance PDFs left


def test_sha_drift_refuses_before_writing(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    first = _run(tmp_path, selection, server, clock)
    assert first.manifest_path is not None
    frozen = first.manifest_path.read_bytes()

    target = next(d for d in selection if d.source_id == "g-cder-1")
    assert target.url is not None
    server.serve(target.url, pdf("changed upstream"))
    local = tmp_path / "raw/fda-guidance/pdfs/g-cder-1.pdf"
    local.write_bytes(pdf("corrupt local copy"))  # forces a refetch that then disagrees
    with pytest.raises(ShaMismatchError):
        _run(tmp_path, selection, server, clock)
    assert first.manifest_path.read_bytes() == frozen


def test_ecfr_cached_text_drift_refuses(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    _run(tmp_path, selection, server, clock)
    cached = next((tmp_path / "raw" / "ecfr").glob("section-2016-12-23-314.50.xml"))
    cached.write_bytes(b"<tampered/>")
    with pytest.raises(ShaMismatchError):
        _run(tmp_path, selection, server, clock)


def test_guidance_requests_are_paced_on_the_fake_clock(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    _run(tmp_path, selection, server, clock)
    ich_and_guidance = [c[1] for c in server.calls if "/download" in c[0] or "ich.org" in c[0]]
    assert len(ich_and_guidance) == 8
    gaps = [b - a for a, b in itertools.pairwise(ich_and_guidance)]
    assert all(g >= 1.0 for g in gaps), gaps


def test_429_retry_after_is_honoured(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    target = next(d for d in selection if d.source_id == "g-cder-1")
    assert target.url is not None
    server.serve(target.url, _http_error(target.url, 429, "3"), pdf("ok"))
    res = _run(tmp_path, selection, server, clock)
    assert res.complete
    assert 3.0 in clock.sleeps
    attempts = [c[1] for c in server.calls if c[0] == target.url]
    assert len(attempts) == 2
    assert attempts[1] - attempts[0] >= 3.0


def test_retries_exhausted_leaves_manifest_unwritten_and_resumable(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    target = next(d for d in selection if d.source_id == "g-cder-2")
    assert target.url is not None
    server.serve(target.url, _http_error(target.url, 503))
    res = _run(tmp_path, selection, server, clock)
    assert not res.complete
    assert res.manifest_path is None
    assert len([c for c in server.calls if c[0] == target.url]) == 4  # 1 try + 3 retries
    assert res.missing
    assert res.missing[0][0] == "g-cder-2"
    assert "transient" in res.missing[0][1]
    assert not sources_paths(tmp_path / "manifests", "v1")[0].exists()

    server.serve(target.url, pdf("now ok"))
    server.calls.clear()
    again = _run(tmp_path, selection, server, clock)
    assert again.complete
    assert [c[0] for c in server.calls] == [target.url]


def test_html_body_served_as_pdf_is_rejected(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    target = next(d for d in selection if d.source_id == "g-cber-4")
    assert target.url is not None
    server.serve(target.url, b"<!doctype html><html>Access denied</html>")
    res = _run(tmp_path, selection, server, clock)
    assert ("g-cber-4", f"{target.url}: not a PDF (body does not start with %PDF-)") in res.missing
    assert not (tmp_path / "raw/fda-guidance/pdfs/g-cber-4.pdf").exists()
    assert not list((tmp_path / "raw/fda-guidance/pdfs").glob("*.part"))
    assert res.complete  # a permanent gap is recorded, not retried forever


def test_404_is_a_permanent_missing(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    target = next(d for d in selection if d.source_id == "g-cder-1")
    assert target.url is not None
    server.serve(target.url, _http_error(target.url, 404))
    res = _run(tmp_path, selection, server, clock)
    assert res.complete
    assert ("g-cder-1", f"{target.url}: HTTP 404") in res.missing
    assert len([c for c in server.calls if c[0] == target.url]) == 1


def test_non_allowlisted_url_and_redirect_are_refused(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    evil = DocSelection(
        "fda_guidance",
        "g-evil",
        "2020-01-01",
        "https://evil.example.com/x.pdf",
        None,
        "distractor",
        "fdag-g-evil",
    )
    res = _run(tmp_path, [*selection, evil], server, clock)
    assert any(s == "g-evil" and "refusing to fetch" in why for s, why in res.missing)
    assert all("evil.example.com" not in c[0] for c in server.calls)

    handler = CheckedRedirectHandler()
    req = urllib.request.Request("https://www.fda.gov/media/1/download")
    with pytest.raises(DownloadError, match="refusing to fetch"):
        handler.redirect_request(
            req, io.BytesIO(), 302, "Found", HTTPMessage(), "https://evil.example.com/x.pdf"
        )


def test_frozen_permanent_gap_is_not_requested_again(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    target = next(d for d in selection if d.source_id == "g-cber-4")
    assert target.url is not None
    server.serve(target.url, b"<html>not a pdf</html>")
    first = _run(tmp_path, selection, server, clock)
    assert first.complete
    server.calls.clear()
    second = _run(tmp_path, selection, server, clock)
    assert second.requests == 0
    assert [s for s, _ in second.missing].count("g-cber-4") == 1


# ---- eCFR failures, circuit breaker, frozen-set guard, refreeze --------------------------------


def _cfr_doc(selection: list[DocSelection], section: str = "314.50") -> DocSelection:
    return next(
        d for d in selection if d.kind == "cfr" and d.source_id == section and not d.removed
    )


def test_ecfr_429_honours_retry_after_and_succeeds(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    target = _cfr_doc(selection)
    assert target.url is not None
    server.serve(target.url, _http_error(target.url, 429, "7"), b"<DIV8/>text")
    res = _run(tmp_path, selection, server, clock)
    assert res.complete
    assert 7.0 in clock.sleeps
    assert [c[0] for c in server.calls].count(target.url) == 2


@pytest.mark.parametrize("failure", ["503", "429", "oserror"])
def test_ecfr_transient_failure_is_not_frozen_as_a_gap(tmp_path: Path, failure: str) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    target = _cfr_doc(selection)
    assert target.url is not None
    err: BaseException = (
        urllib.error.URLError("reset")
        if failure == "oserror"
        else _http_error(target.url, int(failure))
    )
    server.serve(target.url, err)
    res = _run(tmp_path, selection, server, clock)
    assert not res.complete
    assert res.manifest_path is None
    assert any("transient" in why for _, why in res.missing)
    assert not sources_paths(tmp_path / "manifests", "v1")[0].exists()
    server.serve(target.url, b"<DIV8/>recovered")  # the host recovers; the rerun freezes
    again = _run(tmp_path, selection, server, clock)
    assert again.complete
    assert again.missing == [("g-office-nopdf", "no pdf_url in the catalog")]


def test_ecfr_non_429_4xx_is_a_permanent_gap(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    target = _cfr_doc(selection)
    assert target.url is not None
    server.serve(target.url, _http_error(target.url, 404))
    res = _run(tmp_path, selection, server, clock)
    assert res.complete
    assert ("314.50", f"{target.url}: HTTP 404") in res.missing
    assert [c[0] for c in server.calls].count(target.url) == 1


def test_circuit_breaker_stops_after_three_consecutive_transient_failures(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    for d in selection:
        if d.kind == "fda_guidance" and d.url:
            server.serve(d.url, _http_error(d.url, 503))
    res = _run(tmp_path, selection, server, clock)
    assert res.stopped_early
    assert not res.complete
    tried = {c[0] for c in server.calls if c[0].startswith(GUIDANCE_HOST)}
    assert len(tried) == 3  # the 4th document is never attempted (3 retries each = 12 requests)


def test_selection_absent_from_frozen_manifest_is_refused_before_any_download(
    tmp_path: Path,
) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    assert _run(tmp_path, selection, server, clock).complete
    extra = DocSelection(
        "fda_guidance",
        "g-new",
        "2021-01-01",
        f"{GUIDANCE_HOST}/99/download",
        None,
        "distractor",
        "fdag-g-new",
    )
    server.serve(f"{GUIDANCE_HOST}/99/download", pdf("new"))
    server.calls.clear()
    with pytest.raises(SnapshotError, match="absent from it"):
        _run(tmp_path, [*selection, extra], server, clock)
    assert server.calls == []  # refused up front, nothing fetched
    assert not (tmp_path / "raw/fda-guidance/pdfs/g-new.pdf").exists()


def test_refreeze_rewrites_the_manifest_offline_and_keeps_the_pins(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    first = _run(tmp_path, selection, server, clock)
    assert first.manifest_path is not None
    before = first.manifest_path.read_bytes()
    shifted = _select(
        _catalogs(tmp_path),
        REFS,
        _cfg(),
        ich_dates={**DATES, "E6(R3)": _d("2025-02-01")},  # a corrected date changes valid_to
    )
    server.calls.clear()
    with pytest.raises(SnapshotError, match="changes 2 documents"):
        _run(tmp_path, shifted, server, clock)
    res = _run(tmp_path, shifted, server, clock, refreeze=True)
    assert res.complete
    assert res.requests == 0
    assert server.calls == []
    assert first.manifest_path.read_bytes() != before
    rows = {r["doc_id"]: r for r in map(json.loads, first.manifest_path.read_text().splitlines())}
    assert rows["ich-e6-r2"]["valid_to"] == "2025-02-01"
    assert rows["ich-e6-r2"]["valid_from"] == "2016-11-09"
    # a refreeze is still idempotent and keeps the frozen meta in step with the manifest
    again = _run(tmp_path, shifted, server, clock)
    assert again.complete


# ---- CLI -----------------------------------------------------------------------------------

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "retrieval.yaml"


def _cli_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Server, list[str]]:
    import crl_bench.cli as cli

    catalogs = _catalogs(tmp_path)
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    cat_dir = tmp_path / "catalog"
    (cat_dir / "ich-dates.yaml").write_text(
        "entries:\n"
        + "".join(
            f"  {k}: {{date: {v.date}, source: page1, page: 1, milestone: step4}}\n"
            for k, v in DATES.items()
        ),
        "utf-8",
    )
    (cat_dir / "ich-chains.yaml").write_text(
        "chains:\n  - [E6(R2), E6(R3)]\naddenda: []\n", "utf-8"
    )
    real = fetch_corpus
    monkeypatch.setattr(cli, "load_catalogs", lambda *_: catalogs)
    monkeypatch.setattr(cli, "load_references", lambda *_: REFS)
    monkeypatch.setattr(cli, "https_open", server)
    monkeypatch.setattr(
        cli, "fetch_corpus", lambda *a, **k: real(*a, **k, sleep=clock.sleep, clock=clock)
    )
    args = [
        "corpus",
        "fetch",
        "--raw-dir",
        str(tmp_path / "raw"),
        "--manifest-dir",
        str(tmp_path / "manifests"),
        "--catalog-dir",
        str(cat_dir),
        "--config",
        str(CONFIG),
    ]
    return server, args


def test_cli_exit_2_when_retryable_failures_remain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from crl_bench.cli import app

    server, args = _cli_world(tmp_path, monkeypatch)
    target = next(u for u in server.script if u.startswith(GUIDANCE_HOST))
    server.serve(target, _http_error(target, 503))
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "NOT written" in result.stderr
    assert not sources_paths(tmp_path / "manifests", "v1")[0].exists()
    server.serve(target, pdf("recovered"))
    assert CliRunner().invoke(app, args).exit_code == 0


def test_cli_profile_override_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from crl_bench.cli import app

    _, args = _cli_world(tmp_path, monkeypatch)
    bad = CliRunner().invoke(app, [*args, "--profile", "nope"])
    assert bad.exit_code == 1
    assert "--profile must be full or focused" in bad.stderr
    focused = CliRunner().invoke(app, [*args, "--profile", "focused", "--version", "f"])
    assert focused.exit_code == 0, focused.output
    assert "profile focused" in focused.stdout
    meta = json.loads(sources_paths(tmp_path / "manifests", "f")[1].read_text())
    assert meta["profile"] == "focused"
    # the config's own profile is "full": it takes more guidance than the 150-capped focused run
    full = CliRunner().invoke(app, [*args, "--version", "g"])
    assert "profile full" in full.stdout


# ---- final review: breaker reset, per-document pre-check, committed ICH files -----------------


def test_circuit_breaker_resets_only_after_a_successful_request(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    guidance = [d for d in selection if d.kind == "fda_guidance" and d.url]
    nopdf = next(d for d in selection if d.kind == "fda_guidance" and d.url is None)
    for d in guidance:
        assert d.url is not None
        server.serve(d.url, _http_error(d.url, 503))
    # two failures, a document that needs no request, then a third failure: still three in a row
    order = [guidance[0], guidance[1], nopdf, guidance[2], guidance[3]]
    res = _run(tmp_path, order, server, clock)
    assert res.stopped_early
    tried = {c[0] for c in server.calls}
    assert guidance[2].url in tried
    assert guidance[3].url not in tried  # the breaker tripped on the third failure


def test_circuit_breaker_does_reset_after_a_success(tmp_path: Path) -> None:
    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    g = [d for d in selection if d.kind == "fda_guidance" and d.url]
    for d in (g[0], g[1], g[3]):
        assert d.url is not None
        server.serve(d.url, _http_error(d.url, 503))  # g[2] still answers
    res = _run(tmp_path, [g[0], g[1], g[2], g[3]], server, clock)
    assert not res.stopped_early  # two, a success, one: the streak never reached three


@pytest.mark.parametrize("change", ["url", "valid_to", "expected_sha256"])
def test_frozen_precheck_compares_every_document_field(tmp_path: Path, change: str) -> None:
    import dataclasses

    server, clock, selection = _world(tmp_path)
    _serve_ecfr(server, selection)
    assert _run(tmp_path, selection, server, clock).complete
    ich = next(d for d in selection if d.kind == "ich")
    edits: dict[str, dict[str, Any]] = {
        "url": {"url": (ich.url or "") + "?x=1"},
        "valid_to": {"valid_to": date(2099, 1, 1)},
        "expected_sha256": {"expected_sha256": "f" * 64},
    }
    edit = edits[change]
    changed = [dataclasses.replace(d, **edit) if d is ich else d for d in selection]
    server.calls.clear()
    with pytest.raises(SnapshotError, match=rf"changes 1 documents .*{ich.doc_id} \({change}\)"):
        _run(tmp_path, changed, server, clock)
    assert server.calls == []


def test_committed_ich_dates_and_chains_cover_the_committed_catalog() -> None:
    from crl_bench.catalogs.ich import load_ich_records
    from crl_bench.corpus.ich_dates import load_ich_chains, load_ich_dates

    root = Path(__file__).resolve().parents[2]
    dates = load_ich_dates(root / "data/catalogs/ich-dates.yaml")
    chains = load_ich_chains(root / "data/catalogs/ich-chains.yaml")
    verified = [
        r.code for r in load_ich_records(root / "data/manifests")
        if r.verified and r.pdf_url and r.pdf_sha256
    ]  # fmt: skip
    assert len(verified) == 84
    windows = ich_validity(verified, dates, chains)  # raises on any gap or overlap
    assert set(windows) == set(verified)
    assert windows["S6(R1)"] == (date(2011, 6, 30), None)
    assert windows["E6(R2)"][1] == windows["E6(R3)"][0]  # a chain closes at the next revision
    assert all(v[1] is None or v[0] < v[1] for v in windows.values())


# ---- C12: frozen gold's cited guidance joins the corpus (D-025) ---------------------------------


def _gold_with_refs(*targets: list[str]) -> GoldLetter:
    from crl_bench.schemas import Category, CharSpan, CitationStatus, GoldDeficiency, GoldReference

    refs = [
        GoldReference(
            text="ref",
            source="named_in_letter",
            origin="ai_suggested",
            status=CitationStatus.RESOLVED if t else CitationStatus.UNRESOLVED,
            targets=t,
        )
        for t in targets
    ]
    return GoldLetter(
        letter_id="crl-a",
        text_sha256="a" * 64,
        annotator="SILVER",
        deficiencies=[
            GoldDeficiency(
                span=CharSpan(start=0, end=1),
                quote="x",
                primary_category=Category.OTHER,
                references=refs,
            )
        ],
    )


def test_gold_guidance_targets_keeps_only_catalog_guidance_ids() -> None:
    golds = [
        _gold_with_refs(["21 CFR 211"], ["g-device"], []),
        _gold_with_refs(["ICH E6(R3)", "g-cited"]),
    ]
    got = gold_guidance_targets(golds, ["g-device", "g-cited", "g-unused"])
    assert got == {"g-device", "g-cited"}
    assert gold_guidance_targets([], ["g-device"]) == set()


def test_cli_gold_version_passes_gold_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import crl_bench.cli as cli
    from crl_bench.cli import app

    _, args = _cli_world(tmp_path, monkeypatch)
    seen: dict[str, set[str]] = {}
    real_select = select_documents

    def spy(*a: Any, **k: Any) -> list[DocSelection]:
        seen["gold"] = set(k["gold_targets"])
        return real_select(*a, **k)

    monkeypatch.setattr(cli, "select_documents", spy)
    gold_dir = tmp_path / "gold"
    missing = CliRunner().invoke(app, [*args, "--gold-version", "v9", "--gold-dir", str(gold_dir)])
    assert missing.exit_code == 1
    assert "no frozen gold 'v9'" in missing.stderr

    (gold_dir / "v1").mkdir(parents=True)
    (gold_dir / "v1" / "gold-v1-test.jsonl").write_text("{}\n", "utf-8")
    golds = [_gold_with_refs(["21 CFR 211"])]
    monkeypatch.setattr(cli, "load_gold", lambda v, split, **k: golds if split == "test" else [])
    monkeypatch.setattr(cli, "gold_guidance_targets", lambda g, ids: {"stub-target"})
    res = CliRunner().invoke(app, [*args, "--gold-version", "v1", "--gold-dir", str(gold_dir)])
    assert "gold v1: 1 cited guidance targets" in res.stdout
    assert seen["gold"] == {"stub-target"}

    seen.clear()
    assert CliRunner().invoke(app, args).exit_code == 0
    assert seen["gold"] == set()
