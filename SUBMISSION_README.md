# CRL-Bench: submission copy

CRL-Bench tests whether language models can read FDA Complete Response Letters (CRLs) the way a regulatory reviewer would. For each letter a model is asked to:

1. **Find** each deficiency (T1),
2. **Sort** it into one of 11 review disciplines (T2),
3. **Name** the governing FDA guidance, ICH guideline or CFR section (T3),
4. **Plan** a fix in which every action cites a passage (T4).

Code then checks the answer format, catches citations to regulations that do not exist, and scores every answer against a frozen answer key. The full project documentation is in `README.md`, `docs/RUNS.md` and `protocols/`.

## What this copy contains

- All tracked source code, tests, configs, prompts, schemas and manifests (`git archive` of the project).
- `runs/cache/`: every saved model answer used in the report, so scores and the demo replay without calling a model.
- `data/interim/letters/2026-10-05/extracted.jsonl`: the text of the 5 development letters used in the comparison (public openFDA records), needed by the demo's letter explorer.
- `data/contexts/contexts-v1-retrieval-dev-g.*`: the frozen retrieved passages for the "with passages" condition.
- `reports/exploratory/`: the score and run reports behind every number in the report and the demo.

## Run the presentation demo

```bash
uv sync
uv run python scripts/present/server.py
# open http://127.0.0.1:8770
```

## Recompute the scores from the saved answers

```bash
uv run crl-bench score --split dev --gold v1 --model vllm-mistral-small-24b \
    --out /tmp/score-mistral.md
uv run crl-bench score --split dev --gold v1 --model vllm-mistral-small-24b \
    --condition retrieval --contexts data/contexts/contexts-v1-retrieval-dev-g.jsonl \
    --out /tmp/score-mistral-retrieval.md
```

Model aliases: `claude-cli-sonnet-5-5`, `ollama-crl-qwen2.5-14b-16k`, `vllm-qwen2.5-14b`, `vllm-mistral-small-24b`.

## Run the tests

```bash
make verify     # lint, strict typing and the unit tests
```

A few tests check git metadata and are skipped or fail in this unzipped copy; run them from a git clone.

## Re-running the models (optional)

Running models again needs the model servers: Ollama for the laptop model, vLLM on a GPU for the open models (see `docs/HPC.md`), and the Claude Code CLI bridge (`scripts/claude_cli_shim.py`) for Claude. The matrices are `full-dev` and `full-dev-t4` in `configs/exploratory/runs.yaml`; the commands are in `docs/RUNS.md`.

## About the answer key

The answer key was labeled with AI assistance (drafted with Claude Opus 5.5) and is under expert review. Scores measure agreement with the current key.
