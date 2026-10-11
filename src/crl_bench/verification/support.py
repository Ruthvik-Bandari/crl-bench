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


def chunk_premise(premise: str, words: int) -> list[str]:
    """The premise itself when it has at most ``words`` whitespace words, else consecutive
    ``words``-word windows (MiniCheck's rule; the score is the max over windows)."""
    toks = premise.split()
    if len(toks) <= words:
        return [premise]
    return [" ".join(toks[i : i + words]) for i in range(0, len(toks), words)]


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


def score_plan(
    out: RemediationOutput,
    context_ids: Sequence[str],
    passage_text: Callable[[str], str],
    verifier: Verifier,
    cache: VerifierCache,
) -> PlanSupport:
    """Score every claim of every action against each in-context passage it cites."""
    in_ctx = set(context_ids)
    plan = PlanSupport()
    pending: dict[tuple[str, str], list[str]] = {}  # (premise, claim) -> its chunks, in order
    resolved: dict[tuple[str, str], SupportScoreRecord] = {}
    shape: list[tuple[int, list[tuple[str, list[tuple[str, str]]]], list[str], list[str]]] = []
    for i, action in enumerate(out.actions):
        cited = _dedup(action.citation_ids)
        inside = [c for c in cited if c in in_ctx]
        outside = [c for c in cited if c not in in_ctx]
        claims: list[tuple[str, list[tuple[str, str]]]] = []
        for claim in split_claims(action.action):
            keyed: list[tuple[str, str]] = []
            for pid in inside:
                premise = premise_of(passage_text(pid))
                hit = cache.get(verifier, premise, claim)
                if hit is not None:
                    resolved.setdefault((premise, claim), hit)
                elif (premise, claim) not in pending:
                    pending[(premise, claim)] = chunk_premise(premise, verifier.chunk_words)
                keyed.append((pid, premise))
            claims.append((claim, keyed))
        shape.append((i, claims, inside, outside))
    plan.n_cached = len(resolved)
    if pending:
        flat = [(chunk, claim) for (_, claim), chunks in pending.items() for chunk in chunks]
        scores = verifier.score(flat)
        if len(scores) != len(flat):
            raise ValueError(f"verifier returned {len(scores)} scores for {len(flat)} pairs")
        chunk_scores = scores
        at = 0
        for (premise, claim), chunks in pending.items():
            window = chunk_scores[at : at + len(chunks)]
            best = max(w.score for w in window)
            at += len(chunks)
            rec = SupportScoreRecord(
                cache_key=score_key(verifier.version, verifier.config_sha256, premise, claim),
                verifier_version=verifier.version,
                config_sha256=verifier.config_sha256,
                premise_sha256=sha256_text(premise),
                claim_sha256=sha256_text(claim),
                score=best,
                n_chunks=len(chunks),
                truncated=any(w.truncated for w in window),
            )
            cache.put(rec)
            resolved[(premise, claim)] = rec
        plan.n_new = len(pending)
    for i, claims, inside, outside in shape:
        built: list[ClaimSupport] = []
        for claim, keyed in claims:
            per = {pid: resolved[(prem, claim)].score for pid, prem in keyed}
            counts = {pid: resolved[(prem, claim)].n_chunks for pid, prem in keyed}
            cut = any(resolved[(prem, claim)].truncated for _, prem in keyed)
            built.append(ClaimSupport(claim, per, counts, cut, max(per.values()) if per else None))
        got = [c.score for c in built if c.score is not None]
        plan.actions.append(ActionSupport(i, built, inside, outside, min(got) if got else None))
    return plan
