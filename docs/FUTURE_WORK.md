# Future work

Ideas for after the course submission. None of this is part of the benchmark: the headline matrix, prompts and scoring are fixed
by `protocols/decisions.md`, and anything below would be reported as a separate system, never pooled with the headline models.

## 1. Agent tree with context hand-off and a citation ledger

Proposed by Ruthvik Bandari, 2026-11-19.

### Idea

Read a long document with a tree of agents instead of one call. Each agent gets only a slice that fits its context. Each agent
passes a short context note to the next one, so the next agent knows what came before. Every statement any agent makes carries
the references and citations it is based on, and those citations travel up the tree with the statement.

### When it helps, and when it does not

It is for inputs that do not fit, or barely fit, in one call. In the current benchmark nothing is near the limit. These are the
means from the 2026-11-18 Mistral dev smoke ledgers, against a 32,768-token window:

| step | mean input tokens per call |
|---|---|
| T1, one whole letter | about 2,830 |
| T2 closed-book, one deficiency | about 845 |
| T2 with retrieval | about 3,210 |
| T4 with retrieval | about 3,140 |

The longest letter is about 10.4k input tokens (docs/HPC.md). So for letters the tree would not fix a context problem, and it
would not have fixed the Mistral closed-book T2 failure, which happens on the smallest inputs (D-021, amended 2026-11-19).

Where it would help:

- whole guidance documents, or a full submission package, as input instead of 8 retrieved passages;
- several letters for the same application read together (a resubmission history);
- the demo assistant (`feat/demo`), where a user may paste a long document.

The current pipeline is already a shallow tree: T1 splits a letter into deficiencies, and T2 and T4 each work on one deficiency.
This proposal generalises that to more levels and adds an explicit hand-off note.

### Design sketch

```
root (orchestrator): plans the split, merges the final answer
├── section agent 1: reads section 1 ─▶ hand-off note 1 ─┐
├── section agent 2: reads section 2 + note 1 ─▶ note 2 ─┤
│   ├── leaf agent 2a: one chunk                         │
│   └── leaf agent 2b: one chunk                         │
└── section agent 3: reads section 3 + note 2 ─▶ note 3 ─┴─▶ root merges notes and findings
```

1. **Split.** Cut the document on its own structure (headings, numbered items) with the existing chunker
   (`src/crl_bench/verification/chunking.py`, `src/crl_bench/corpus`). Give each agent a token budget below its window minus the
   output cap (the same rule the runner already enforces with `context_window` and `task_max_tokens`).
2. **Hand-off note.** A small JSON object, schema-checked like every other output: a running summary (capped length), open
   questions, entities seen so far, and the citation ids behind each point. The next agent gets the previous note plus its own slice.
3. **Citation ledger.** Every claim is stored with `citation_ids` in the existing `doc#section#chunk` form (`schemas.py`, the
   `CitationId` pattern), plus the agent and the tree path that produced it. A claim without a citation is marked unsupported,
   never dropped silently.
4. **Merge.** The root combines the leaf findings and notes, removes duplicates and keeps the union of citations per claim.
5. **Check.** Run the MiniCheck support verifier (`src/crl_bench/verification`, docs/VERIFIER.md) on every (claim, cited chunk)
   pair, so the final answer shows which citations actually support it.

### How to evaluate it

- Compare it with the single-call system on the same items and the same gold: T1 F1, T2 accuracy, citation precision and verifier
  support rate, plus cost (calls, tokens, latency).
- Keep closed-book and retrieval separate. In closed-book mode the agents must not receive passages, or the condition becomes
  retrieval.
- Report it apart from the headline models, as D-021 does for the exploratory Claude arm.

### Risks

- Errors compound down the chain: a wrong note misleads every later agent. Log every note so a failure can be traced.
- More calls cost more time and money; measure before scaling.
- Summaries can drop the detail a later agent needs. The citation ledger keeps the original evidence reachable.

### First steps

1. Pick one long-input task (for example, a whole guidance document) and collect 5 to 10 dev examples.
2. Define the hand-off note and ledger schemas in `src/crl_bench/schemas.py`, with tests.
3. Build a two-level version (root plus section agents) through the existing provider and run store, so records are cached and
   hashed like the other tasks.
4. Run it on the dev examples on Explorer and compare with the single-call baseline before adding more levels.
