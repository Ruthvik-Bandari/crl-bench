"""Which expected (item, trial) runs have no usable cached record (the "missing runs" list).

An ``error`` is uncached by design (the runner returns it and retries on resume), so an error
shows up here as an absent record. A record whose status is ``error`` that is somehow in the cache
is also listed (reason ``error``). ``format_failure`` and ``refusal`` are completed runs: not
missing.

An expected run is matched on (item_id, task, condition, model, trial) AND the model_version and
prompt_sha256 it names, so a re-pulled model or another prompt reads as missing; when it names an
``input_sha256`` that must match too (an edited quote or letter reads as missing), and likewise an
``output_schema_sha256`` (a changed output schema or json mode reads as missing). A full
``RunKey`` is also accepted and then matches on its cache key exactly.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from crl_bench.hashing import cache_key
from crl_bench.runs.cache import ResponseCache
from crl_bench.schemas import Condition, RunKey, RunRecord, Task

ParamValue = float | int | str | bool | None


@dataclass(frozen=True)
class ExpectedRun:
    item_id: str
    task: Task
    condition: Condition
    model: str
    trial: int
    model_version: str
    prompt_sha256: str
    input_sha256: str | None = None  # None: input not checked (e.g. letter text unavailable)
    # key params the record must carry (model params: temperature, seed, max tokens; retrieval
    # conditions: corpus, config, index view); None:
    # not checked. Sorted (name, value) pairs, so the run is hashable.
    params: tuple[tuple[str, ParamValue], ...] | None = None
    output_schema_sha256: str | None = None  # None: schema not checked


@dataclass(frozen=True)
class MissingRun:
    item_id: str
    task: Task
    condition: Condition
    model: str
    trial: int
    reason: Literal["absent", "error"]


_Slot = tuple[str, Task, Condition, str, int]


def _slot(item_id: str, task: Task, condition: Condition, model: str, trial: int) -> _Slot:
    return (item_id, task, condition, model, trial)


def missing_runs(
    expected: Iterable[ExpectedRun | RunKey], cache: ResponseCache
) -> list[MissingRun]:
    """Expected runs with no cached record, or whose cached record has status ``error``.

    Sorted by (task, item_id, trial) so the output is deterministic.
    """
    wanted = list(expected)
    by_slot: dict[_Slot, list[RunRecord]] = defaultdict(list)
    if wanted:
        for rec in cache.iter_records():
            k = rec.key
            by_slot[_slot(k.item_id, k.task, k.condition, k.model, k.trial_id)].append(rec)
    out: list[MissingRun] = []
    for exp in wanted:
        if isinstance(exp, RunKey):
            slot = _slot(exp.item_id, exp.task, exp.condition, exp.model, exp.trial_id)
            ck, ver, sha, inp, osc = cache_key(exp), None, None, None, None
        else:
            slot = _slot(exp.item_id, exp.task, exp.condition, exp.model, exp.trial)
            ck, ver, sha, inp = None, exp.model_version, exp.prompt_sha256, exp.input_sha256
            osc = exp.output_schema_sha256
        need = () if isinstance(exp, RunKey) else (exp.params or ())
        found = [
            r
            for r in by_slot.get(slot, [])
            if (ck is None or r.cache_key == ck)
            and (ver is None or r.key.model_version == ver)
            and (sha is None or r.key.prompt_sha256 == sha)
            and (inp is None or r.key.input_sha256 == inp)
            and (osc is None or r.key.output_schema_sha256 == osc)
            and all(r.key.params.get(k) == v for k, v in need)
        ]
        if any(r.status != "error" for r in found):
            continue
        out.append(MissingRun(*slot, "error" if found else "absent"))
    return sorted(out, key=lambda m: (m.task.value, m.item_id, m.trial))
