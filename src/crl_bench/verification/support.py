"""Support scores of a T4 plan: claims x cited passages, cached, threshold-free.

The premise of a (claim, passage) pair is ``neutralize(stored text)``: exactly the body
``passages_block`` put inside ``<passage id=...>`` for the model. A claim's score is the max over
its in-context cited passages, a step's score the min over its claims; labels come later from a
locked threshold. Uncited actions and ids outside the context get no score (they are flagged).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from crl_bench.hashing import canonical_json, sha256_text
from crl_bench.prompts import neutralize
from crl_bench.runs.cache import CacheError
from crl_bench.schemas import RemediationOutput, SupportScoreRecord
from crl_bench.verification.base import Verifier
from crl_bench.verification.claims import split_claims

DEFAULT_VERIFIER_CACHE = Path("runs/verifier")


def premise_of(stored_text: str) -> str:
    """The premise: the stored passage text as the prompt rendered it (neutralized)."""
    return neutralize(stored_text)


def score_key(verifier_version: str, config_sha256: str, premise: str, claim: str) -> str:
    return sha256_text(
        canonical_json(
            {
                "verifier": verifier_version,
                "config": config_sha256,
                "premise": sha256_text(premise),
                "claim": sha256_text(claim),
            }
        )
    )


class VerifierCache:
    """Content-addressed score cache: ``root/<k[:2]>/<k>.json``. Never overwrites; text-free."""

    def __init__(self, root: Path = DEFAULT_VERIFIER_CACHE) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, verifier: Verifier, premise: str, claim: str) -> SupportScoreRecord | None:
        key = score_key(verifier.version, verifier.config_sha256, premise, claim)
        path = self._path(key)
        try:
            rec = SupportScoreRecord.model_validate_json(path.read_text("utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            raise CacheError(f"{path}: unreadable or corrupt score record") from exc
        if rec.cache_key != key:
            raise CacheError(f"{path}: cache_key does not match its contents (tampered?)")
        return rec

    def put(self, rec: SupportScoreRecord) -> bool:
        """True if this call created the entry, False if identical bytes were already there;
        ``CacheError`` if a different record exists."""
        path = self._path(rec.cache_key)
        data = rec.model_dump_json().encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.read_bytes() == data:
                    return False
                raise CacheError(f"{path}: refusing to overwrite a different score") from None
            return True
        finally:
            Path(tmp).unlink(missing_ok=True)

    def iter_records(self) -> list[SupportScoreRecord]:
        return [
            SupportScoreRecord.model_validate_json(p.read_text("utf-8"))
            for p in sorted(self.root.glob("*/*.json"))
        ]


@dataclass(frozen=True)
class ClaimSupport:
    claim: str
    passage_scores: dict[str, float]  # in-context cited id -> support score
    n_chunks: dict[str, int]
    truncated: bool  # any scored (premise, claim) pair had its input cut
    score: float | None  # max over the passages; None when no in-context passage was cited


@dataclass(frozen=True)
class ActionSupport:
    index: int
    claims: list[ClaimSupport]
    cited_in_context: list[str]
    cited_out_of_context: list[str]
    score: float | None  # min over the claims' scores; None when nothing was scored

    @property
    def has_out_of_context(self) -> bool:
        """Cites at least one id the prompt never showed (alone or beside in-context ones)."""
        return bool(self.cited_out_of_context)

    @property
    def uncited(self) -> bool:
        return not self.cited_in_context and not self.cited_out_of_context

    @property
    def out_of_context_only(self) -> bool:
        return bool(self.cited_out_of_context) and not self.cited_in_context


@dataclass
class PlanSupport:
    actions: list[ActionSupport] = field(default_factory=list)
    n_new: int = 0  # (premise, claim) scores computed by the verifier in this call
    n_cached: int = 0


def _dedup(ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(ids))


_Shape = list[tuple[int, list[tuple[str, list[tuple[str, str]]]], list[str], list[str]]]


def _shape(
    out: RemediationOutput, context_ids: Sequence[str], passage_text: Callable[[str], str]
) -> _Shape:
    """Per action: (index, [(claim, [(passage id, premise)])], in-context ids, out-of-context
    ids). The premise is ``premise_of`` of the stored passage text."""
    in_ctx = set(context_ids)
    shape: _Shape = []
    for i, action in enumerate(out.actions):
        cited = _dedup(action.citation_ids)
        inside = [c for c in cited if c in in_ctx]
        outside = [c for c in cited if c not in in_ctx]
        claims = [
            (claim, [(pid, premise_of(passage_text(pid))) for pid in inside])
            for claim in split_claims(action.action)
        ]
        shape.append((i, claims, inside, outside))
    return shape


def _assemble(
    shape: _Shape, resolved: dict[tuple[str, str], SupportScoreRecord]
) -> list[ActionSupport]:
    actions: list[ActionSupport] = []
    for i, claims, inside, outside in shape:
        built: list[ClaimSupport] = []
        for claim, keyed in claims:
            per = {pid: resolved[(prem, claim)].score for pid, prem in keyed}
            counts = {pid: resolved[(prem, claim)].n_chunks for pid, prem in keyed}
            cut = any(resolved[(prem, claim)].truncated for _, prem in keyed)
            built.append(ClaimSupport(claim, per, counts, cut, max(per.values()) if per else None))
        step = [c.score for c in built if c.score is not None]
        actions.append(ActionSupport(i, built, inside, outside, min(step) if step else None))
    return actions


class ScoreIndex:
    """Read-only view of the cached scores of one verifier version and config, by
    (premise sha, claim sha). ``score remediation`` reads scores through this and never calls a
    verifier."""

    def __init__(self, records: Sequence[SupportScoreRecord]) -> None:
        self._by: dict[tuple[str, str], SupportScoreRecord] = {
            (r.premise_sha256, r.claim_sha256): r for r in records
        }

    def get(self, premise: str, claim: str) -> SupportScoreRecord | None:
        return self._by.get((sha256_text(premise), sha256_text(claim)))

    def __len__(self) -> int:
        return len(self._by)


def read_index(cache: VerifierCache, version: str, config_sha256: str) -> ScoreIndex:
    return ScoreIndex(
        [
            r
            for r in cache.iter_records()
            if r.verifier_version == version and r.config_sha256 == config_sha256
        ]
    )


def versions_in(cache: VerifierCache) -> list[tuple[str, str]]:
    """The distinct (verifier version, config sha) pairs the cache holds, sorted."""
    return sorted({(r.verifier_version, r.config_sha256) for r in cache.iter_records()})


def lookup_plan(
    out: RemediationOutput,
    context_ids: Sequence[str],
    passage_text: Callable[[str], str],
    index: ScoreIndex,
) -> PlanSupport | None:
    """The plan's support from cached scores only; None when any (premise, claim) pair the plan
    needs has no cached score."""
    shape = _shape(out, context_ids, passage_text)
    resolved: dict[tuple[str, str], SupportScoreRecord] = {}
    for _, claims, _, _ in shape:
        for claim, keyed in claims:
            for _, premise in keyed:
                hit = index.get(premise, claim)
                if hit is None:
                    return None
                resolved[(premise, claim)] = hit
    return PlanSupport(_assemble(shape, resolved), 0, len(resolved))


def score_plan(
    out: RemediationOutput,
    context_ids: Sequence[str],
    passage_text: Callable[[str], str],
    verifier: Verifier,
    cache: VerifierCache,
) -> PlanSupport:
    """Score every claim of every action against each in-context passage it cites."""
    plan = PlanSupport()
    pending: list[tuple[str, str]] = []  # (premise, claim) pairs the cache lacks, in order
    resolved: dict[tuple[str, str], SupportScoreRecord] = {}
    shape = _shape(out, context_ids, passage_text)
    for _, claims, _, _ in shape:
        for claim, keyed in claims:
            for _, premise in keyed:
                hit = cache.get(verifier, premise, claim)
                if hit is not None:
                    resolved.setdefault((premise, claim), hit)
                elif (premise, claim) not in pending:
                    pending.append((premise, claim))
    plan.n_cached = len(resolved)
    if pending:
        scores = verifier.score(pending)
        if len(scores) != len(pending):
            raise ValueError(f"verifier returned {len(scores)} scores for {len(pending)} pairs")
        for (premise, claim), got in zip(pending, scores, strict=True):
            rec = SupportScoreRecord(
                cache_key=score_key(verifier.version, verifier.config_sha256, premise, claim),
                verifier_version=verifier.version,
                config_sha256=verifier.config_sha256,
                premise_sha256=sha256_text(premise),
                claim_sha256=sha256_text(claim),
                score=got.score,
                n_chunks=got.n_chunks,
                truncated=got.truncated,
            )
            cache.put(rec)
            resolved[(premise, claim)] = rec
        plan.n_new = len(pending)
    plan.actions = _assemble(shape, resolved)
    return plan
