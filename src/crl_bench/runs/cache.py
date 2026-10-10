"""Content-addressed response cache. A cached record is never overwritten.

Layout: ``root/<k[:2]>/<k>.json`` with ``k = cache_key(record.key)``. ``trial_id`` is part of
the key, so repeated samples of one item occupy distinct files.
"""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

from pydantic import ValidationError

from crl_bench.hashing import cache_key
from crl_bench.schemas import RunKey, RunRecord

DEFAULT_CACHE_ROOT = Path("runs/cache")


class CacheError(Exception):
    """A cache entry is corrupt, tampered with, or would be overwritten by a different record."""


class ResponseCache:
    def __init__(self, root: Path = DEFAULT_CACHE_ROOT) -> None:
        self.root = root

    def path_for(self, key: RunKey) -> Path:
        k = cache_key(key)
        return self.root / k[:2] / f"{k}.json"

    def get(self, key: RunKey) -> RunRecord | None:
        """Return the validated record, ``None`` if absent. Never returns or deletes a bad one."""
        path = self.path_for(key)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as exc:
            raise CacheError(f"{path}: unreadable: {exc}") from exc
        try:
            record = RunRecord.model_validate_json(text)
        except ValidationError as exc:
            raise CacheError(f"{path}: corrupt cache record ({exc.error_count()} errors)") from exc
        if record.cache_key != cache_key(record.key) or record.cache_key != cache_key(key):
            raise CacheError(f"{path}: cache_key does not match the record's key (tampered?)")
        return record

    def iter_records(self, *, strict: bool = False) -> Iterator[RunRecord]:
        """Every record in the cache, in path order.

        Files that no longer validate as a ``RunRecord`` (older layouts, e.g. from before
        ``output_schema_sha256`` joined the key; no current key can reach them) are skipped
        unless ``strict``, which raises ``CacheError``. A record whose ``cache_key`` does not
        match its key always raises (tampering).
        """
        for path in sorted(self.root.glob("*/*.json")):
            try:
                record = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValidationError) as exc:
                if strict:
                    raise CacheError(f"{path}: unreadable or corrupt cache record") from exc
                continue
            if record.cache_key != cache_key(record.key):
                raise CacheError(f"{path}: cache_key does not match the record's key (tampered?)")
            yield record

    def put(self, record: RunRecord) -> bool:
        """Store ``record``. Returns True if this call created the entry, False if an
        identical one already existed. Never replaces a file: the entry is published with
        ``os.link`` (fails if the target exists), so concurrent writers (e.g. SLURM array
        tasks on a shared cache) cannot overwrite each other. Raises ``CacheError`` if a
        different record already exists for this key.
        """
        if record.cache_key != cache_key(record.key):
            raise CacheError("record.cache_key does not match cache_key(record.key)")
        path = self.path_for(record.key)
        data = record.model_dump_json().encode("utf-8")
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
                return self._same_as_existing(path, data)
            # Network filesystems can misreport link(); verify what is actually there.
            if path.read_bytes() != data:
                raise CacheError(f"{path}: entry differs after write (concurrent writer?)")
            return True
        finally:
            Path(tmp).unlink(missing_ok=True)

    @staticmethod
    def _same_as_existing(path: Path, data: bytes) -> bool:
        try:
            existing = path.read_bytes()
        except OSError as exc:
            raise CacheError(f"{path}: unreadable: {exc}") from exc
        if existing == data:
            return False
        raise CacheError(f"{path}: refusing to overwrite a different cached record")


def sweep_stale_tmp(cache_root: Path, older_than_s: float = 86400) -> int:
    """Remove ``.*.tmp`` files left in the cache by crashed writers; returns how many.

    Only files older than ``older_than_s`` go, so a live writer's temp file is left alone.
    """
    cutoff = time.time() - older_than_s
    removed = 0
    for path in cache_root.glob("*/.*.tmp"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except FileNotFoundError:
            continue  # another sweeper got there first
    return removed
