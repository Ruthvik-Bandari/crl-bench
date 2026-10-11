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
from tests.golden_world import GOLDEN, T4_RESPONSES, golden_t4_matrix, run_golden

REPO = Path(__file__).resolve().parents[1]


def record(model: str, invalid_at: int | None, t4: bool = False) -> int:
    if os.environ.get("CRL_BENCH_LIVE") != "1":
        print("recording calls a real local model: set CRL_BENCH_LIVE=1", file=sys.stderr)
        return 1
    cfg = load_models(REPO / "configs" / "models.yaml")[model]
    check_billing(cfg, allow_paid=False, budget_usd=None)  # local and unbilled only
    path = T4_RESPONSES if t4 else GOLDEN / "responses.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with OpenAICompatibleProvider(cfg) as inner:
        recording = RecordingProvider(inner, path, invalid_at=invalid_at)
        with tempfile.TemporaryDirectory() as work:  # a throwaway cache, never runs/
            run_golden(
                Path(work),
                lambda _alias: nullcontext(recording),
                progress=print,
                matrix=golden_t4_matrix() if t4 else None,
            )
    print(f"recorded {sum(1 for _ in path.open())} responses in {path}")
    return 0


def write_t4_scores() -> int:
    """Replay the recorded T4 fixture and write ``verifier-scores.json`` (no model call)."""
    import json

    from crl_bench.providers.recorded import RecordedProvider
    from tests.golden_world import T4_SCORES, scores_from_pairs

    provider = RecordedProvider(T4_RESPONSES)
    with tempfile.TemporaryDirectory() as work:
        g = run_golden(Path(work), lambda _a: nullcontext(provider), matrix=golden_t4_matrix())
        rows = scores_from_pairs(g)
    doc = {
        "_synthetic": True,
        "_note": "fixed hash-derived scores for the golden T4 test; not a measurement",
        "scores": rows,
    }
    T4_SCORES.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", "utf-8")
    print(f"wrote {len(rows)} scores to {T4_SCORES}")
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m tests.golden_record")
    p.add_argument(
        "--model", required=False, default="", help="alias in configs/models.yaml (local only)"
    )
    p.add_argument(
        "--invalid-at", type=int, default=None,
        help="1-based T2 request answered by a hand-written invalid response",
    )  # fmt: skip
    p.add_argument(
        "--t4-scores", action="store_true",
        help="write the T4 verifier score table from the recorded fixture (no model call)",
    )  # fmt: skip
    p.add_argument(
        "--t4", action="store_true",
        help="record the T4 fixture (tests/fixtures/golden/t4/responses-t4.jsonl) instead",
    )  # fmt: skip
    args = p.parse_args(argv)
    if args.t4_scores:
        return write_t4_scores()
    if not args.model:
        p.error("--model is required to record")
    return record(args.model, args.invalid_at, args.t4)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
