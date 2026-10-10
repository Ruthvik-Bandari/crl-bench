"""Run store: cache + ledger. Resume = ``get`` first; the runner ledgers every completed call."""

from __future__ import annotations

from pathlib import Path

from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.ledger import Ledger
from crl_bench.schemas import RunKey, RunRecord


class RunStore:
    def __init__(self, root: Path = Path("runs")) -> None:
        self.cache = ResponseCache(root / "cache")
        self.ledger = Ledger(root / "ledger")

    def get(self, key: RunKey) -> RunRecord | None:
        return self.cache.get(key)
