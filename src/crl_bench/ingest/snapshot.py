"""Shared freeze logic for manifest snapshots.

A snapshot is a text-free JSONL manifest plus a ``.meta.json`` that pins the manifest's
sha256. Once the meta exists, a rebuild that would change the manifest is refused before
anything is written.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from crl_bench.io import atomic_write_text


class SnapshotError(RuntimeError):
    pass


def to_jsonl(rows: Sequence[BaseModel]) -> str:
    return "".join(row.model_dump_json() + "\n" for row in rows)


def guard_frozen(
    previous_manifest_sha256: str | None, new_sha256: str, meta_path: Path, label: str
) -> None:
    """Raise if a frozen manifest (``previous_manifest_sha256``) differs from the new one."""
    if previous_manifest_sha256 is not None and previous_manifest_sha256 != new_sha256:
        raise SnapshotError(
            f"classification or IDs changed for frozen {label} "
            f"(manifest sha256 {new_sha256[:12]} != frozen {previous_manifest_sha256[:12]}); "
            f"nothing was written. Re-freeze deliberately by deleting {meta_path.name}"
        )


def write_snapshot(
    manifest_path: Path, manifest_text: str, meta_path: Path, meta: BaseModel
) -> None:
    """Write the manifest, then its meta, each atomically."""
    atomic_write_text(manifest_path, manifest_text)
    atomic_write_text(meta_path, meta.model_dump_json(indent=2) + "\n")
