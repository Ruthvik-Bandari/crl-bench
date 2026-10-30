# Golden T4 fixture

Synthetic like the parent fixture (same three letters, gold and corpus; nothing here is real).

| file | what it is |
|---|---|
| `responses-t4.jsonl` | 54 model responses recorded once from `vllm-qwen2.5-14b` (the same Qwen2.5-14B-Instruct, served by vLLM 0.31.0 on Explorer H200, Slurm 11504174, 2026-10-30) for the matrix `golden-t4` (T1 for the `#d` inputs, T4 on `#g` and `#d`, closed-book and retrieval, 2 trials) under the grammar schemas of the D-019 amendment; append-only, all real (no hand-written line) |
| `verifier-scores.json` | the FakeVerifier table: a fixed hash-derived score per (cited passage, claim) pair; synthetic, not a measurement |
| `expected/` | the run report, the `verify run` counts (without the wall clock) and the T4 score report the replay must reproduce byte for byte |

`tests/unit/test_golden_t4.py` replays the recording through the real executor, then `verify run`
with the fake verifier, then the T4 scorer, and checks a second pass makes no model and no verifier
call. The gold of the three letters has no FDA requests, so `#g` items show "(none stated)" and
the request-coverage metrics are exercised on `#d` only. Under the grammar schemas every
recorded response is valid (no `format_failure`, no repair; the 2026-10-11 Ollama recording had 3 and 1), and every plan has
one uncited action, so multi-action and cited-plan scoring are covered by the unit tests, not by this fixture. To re-record after a deliberate change (empty the file first):

    rm tests/fixtures/golden/t4/responses-t4.jsonl
    CRL_BENCH_LIVE=1 uv run python -m tests.golden_record --model vllm-qwen2.5-14b --t4   # or the Ollama alias
    uv run python -m tests.golden_record --t4-scores
    GOLDEN_UPDATE=1 pytest tests/unit/test_golden_t4.py
