"""Record the golden fixture's model responses from a local model (once; append-only).

    CRL_BENCH_LIVE=1 uv run python -m tests.golden_record \
        --model ollama-crl-qwen2.5-14b-16k --invalid-at 3

Local and unbilled models only (``check_billing``); the work cache is a throwaway temp directory,
never ``runs/``; the only file written is ``tests/fixtures/golden/responses.jsonl``. See
``tests/fixtures/golden/README.md``.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

from crl_bench.providers.config import load_models
from crl_bench.providers.guard import check_billing
from crl_bench.providers.openai_compatible import OpenAICompatibleProvider
from crl_bench.providers.recorded import RecordingProvider
from tests.golden_world import GOLDEN, run_golden

REPO = Path(__file__).resolve().parents[1]


def record(model: str, invalid_at: int | None) -> int:
    if os.environ.get("CRL_BENCH_LIVE") != "1":
        print("recording calls a real local model: set CRL_BENCH_LIVE=1", file=sys.stderr)
        return 1
    cfg = load_models(REPO / "configs" / "models.yaml")[model]
    check_billing(cfg, allow_paid=False, budget_usd=None)  # local and unbilled only
    path = GOLDEN / "responses.jsonl"
    with OpenAICompatibleProvider(cfg) as inner:
        recording = RecordingProvider(inner, path, invalid_at=invalid_at)
        with tempfile.TemporaryDirectory() as work:  # a throwaway cache, never runs/
            run_golden(Path(work), lambda _alias: nullcontext(recording), progress=print)
    print(f"recorded {sum(1 for _ in path.open())} responses in {path}")
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m tests.golden_record")
    p.add_argument("--model", required=True, help="alias in configs/models.yaml (local only)")
    p.add_argument(
        "--invalid-at", type=int, default=None,
        help="1-based T2 request answered by a hand-written invalid response",
    )  # fmt: skip
    args = p.parse_args(argv)
    return record(args.model, args.invalid_at)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
