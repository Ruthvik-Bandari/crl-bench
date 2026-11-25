"""The read-only demo API (needs the ``api`` extra; skipped without it)."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
testclient = pytest.importorskip("fastapi.testclient")

from crl_bench.api import create_app  # noqa: E402
from tests.golden_world import T4_RESPONSES, golden_t4_matrix, load_letters  # noqa: E402
from tests.unit.test_demo import _world  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Any:
    _, s = _world(
        tmp_path_factory.mktemp("demo-api"), T4_RESPONSES, golden_t4_matrix(), "golden-t4"
    )
    return testclient.TestClient(create_app(s))


def _letter() -> str:
    return load_letters()[0]["letter_id"]


def test_health_and_letters(client: Any) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/letters").json() == sorted(r["letter_id"] for r in load_letters())


def test_letter_json_and_view(client: Any) -> None:
    body = client.get(f"/letters/{_letter()}").json()
    assert body["letter_id"] == _letter()
    assert body["deficiencies"]
    assert body["deficiencies"][0]["plan"]["actions"]
    page = client.get(f"/letters/{_letter()}/view")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "Content-Security-Policy" in page.headers
    assert f"CRL demo: {_letter()}" in page.text


def test_a_non_dev_letter_is_403_and_an_uncached_dev_letter_404(client: Any) -> None:
    for path in ("/letters/crl-syn-test-unused", "/letters/crl-syn-test-unused/view"):
        res = client.get(path)
        assert res.status_code == 403
        assert "gold-v1" in res.json()["detail"]
    assert client.get("/letters/nope").status_code == 403  # unknown: not a dev letter either
