"""Release hygiene: Docker build context and base-image pins."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _lines(name: str) -> list[str]:
    return (ROOT / name).read_text().splitlines()


def test_root_json_excluded_from_docker_context_and_git() -> None:
    # Stray Label Studio task/export files (pilot.json, double.json) carry letter text.
    assert "/*.json" in _lines(".dockerignore")
    assert "/*.json" in _lines(".gitignore")


def test_base_images_pinned_by_digest() -> None:
    froms = [x for x in _lines("Dockerfile") if x.startswith(("FROM ", "COPY --from="))]
    assert froms
    for line in froms:
        assert re.search(r"@sha256:[0-9a-f]{64}", line), line
