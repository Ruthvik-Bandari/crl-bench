"""Run store: cache + ledger. Resume = ``get`` first; only genuinely new calls are ledgered."""

from __future__ import annotations

from pathlib import Path

from crl_bench.providers.config import ModelConfig
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.ledger import Ledger, make_entry
from crl_bench.schemas import RunKey, RunRecord


class RunStore:
    def __init__(self, root: Path = Path("runs")) -> None:
        self.cache = ResponseCache(root / "cache")
        self.ledger = Ledger(root / "ledger.jsonl")

    def get(self, key: RunKey) -> RunRecord | None:
        return self.cache.get(key)

    def record_new(self, record: RunRecord, config: ModelConfig) -> bool:
        """Cache a freshly made call and ledger it. Returns False (no ledger line) if the
        identical record was already cached; raises ``CacheError`` for a conflicting one."""
        if not self.cache.put(record):
            return False
        self.ledger.append(make_entry(record, config))
        return True
