# Future work

Ideas for after the course submission. None of this is part of the benchmark: the headline matrix, prompts and scoring are fixed
by `protocols/decisions.md`, and anything below would be reported as a separate system, never pooled with the headline models.

## 1. Agent tree with a synchronized context (Context-Augmented Generation) and a citation ledger

Proposed by Ruthvik Bandari, 2026-11-19.

### Idea

Read a long document with a tree of agents instead of one call. Each agent gets only a slice that fits its context. All agents
share one synchronized context, so every agent knows what the others have found. Every statement any agent makes carries the
references and citations it is based on, and those citations travel with the statement to the final answer.

The shared context follows the Context-Augmented Generation pattern: an explicit context manager in front of an unchanged RAG
pipeline that "assembles and normalizes runtime context". RAG answers "what information is relevant"; the context manager adds "to
whom, in what situation, and under what constraints" (Ali, InfoQ, 2026; the term is not standardised, and some authors use "CAG"
for Cache-Augmented Generation instead, see the speed-up below).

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
This proposal generalises that to more levels and makes the shared context explicit.

### Design: a context manager as the single source of truth

Agents never pass notes to each other. They read from and write to one context manager, which keeps a versioned context object:

```
              ┌──────────── context manager (single source of truth, version v) ────────────┐
              │ letter: application type, letter date · condition: closed-book / retrieval  │
              │ progress: sections done · deficiencies found · citation ledger              │
              └───────▲──────────────────▲──────────────────▲──────────────────────────────┘
            read v / write    read v / write     read v / write
                agent 1           agent 2            agent 3      (same level, run in parallel on version v)
```

1. **Split.** Cut the document on its own structure (headings, numbered items) with the existing chunker
   (`src/crl_bench/verification/chunking.py`, `src/crl_bench/corpus`). Give each agent a token budget below its window minus the
   output cap (the rule the runner already enforces with `context_window` and `task_max_tokens`).
2. **Context object.** A schema-checked JSON object, built from data the project already has:
   - letter facts: application type (NDA or BLA, from the letter id) and letter date. The date also fixes which guidance was in
     force, the same point-in-time rule retrieval already applies as a pre-filter (`docs/plans/2026-10-11-pr6-retrieval.md`);
   - the condition (closed-book or retrieval), so no agent receives passages in a closed-book run;
   - progress: sections done, deficiencies found so far with their FDA requests, categories assigned;
   - the citation ledger (item 4).
3. **Read.** Every agent at one level reads the same version v, plus its own slice. It sees the structured context, not the full
   history of every other agent.
4. **Write.** Each agent returns findings. Every claim carries `citation_ids` in the existing `doc#section#chunk` form
   (`schemas.py`, `CitationId`), plus the agent and tree path that produced it. A claim without a citation is marked unsupported,
   never dropped silently.
5. **Synchronize.** When a level finishes, the manager merges what its agents wrote: removes duplicates, runs references through
   the existing citation resolver (`load_catalogs` + `resolve_all`), keeps the union of citations per claim, and publishes version
   v+1 for the next level. This merge is the only place where the shared context changes, so agents cannot overwrite each other.
6. **Answer and check.** The root builds the final answer from the last version. The MiniCheck support verifier
   (`src/crl_bench/verification`, docs/VERIFIER.md) scores every (claim, cited chunk) pair, so the answer shows which citations
   actually support it.

Why a manager instead of a chain of hand-off notes (agent 1 → agent 2 → agent 3): a wrong note in a chain misleads every later
agent, while here each agent sees only the manager's merged and checked version; agents on one level can run in parallel; and the
citation rule is enforced in one place.

### Optional speed-up: Cache-Augmented Generation

Cache-Augmented Generation (Chan et al., WWW '25) preloads the relevant documents into the context once and reuses their KV cache
for every query, with no retrieval step. The paper says it suits knowledge "of a manageable size" and "becomes impractical for
significantly larger datasets"; its tests used 21k to 85k tokens on Llama 3.1 8B.

- **Scale.** The corpus v1 chunks hold 1,708 documents and about 14.0 million tokens (`approx_tokens`, characters / 4, not the
  model tokenizer), about 427 times a 32,768-token window. Whole-library preloading is not possible. One document usually fits:
  median about 5,900 tokens, 90th percentile about 19,200, maximum about 124,000.
- **Already available.** vLLM's prefix cache is on in our runs (`enable_prefix_caching=True` in the Mistral vLLM log), and the
  2026-11-18 Mistral retrieval and T4 job reported a 75.5% prefix-cache hit rate. Any prompts that start with the same text reuse
  its cache automatically.
- **How to use it here.** Put the parts every agent shares first and keep them byte-identical: system prompt, then the document,
  then the context object. Keep the ledger append-only, because changing an earlier entry invalidates the cache from that point.
  Put each agent's own instruction last.
- **Hybrid.** For the full library, preload the core documents for a letter and retrieve the rest; the CAG paper names this
  hybrid as future work.

### How to evaluate it

- Compare it with the single-call system on the same items and the same gold: T1 F1, T2 accuracy, citation precision and verifier
  support rate, plus cost (calls, tokens, latency, prefix-cache hit rate).
- Keep closed-book and retrieval separate. In closed-book mode the context object must not hold passages, or the condition becomes
  retrieval. Preloading guidance documents is a third knowledge condition, reported on its own.
- Report it apart from the headline models, as D-021 does for the exploratory Claude arm.

### Risks

- A wrong merge still affects every later level. Log every context version so a failure can be traced to the level that caused it.
- More calls cost more time and money; measure before scaling.
- The context object can drop detail a later agent needs. The citation ledger keeps the original evidence reachable.
- Whether supplying documents in context stops the Mistral closed-book padding, as retrieval did, is untested.

### Related work to read first

- ExtAgents: Liu et al., "Scaling External Knowledge Input Beyond Context Windows of LLMs via Multi-Agent Collaboration",
  ACL 2026, arXiv 2505.21471. The closest published version of this tree: it splits external knowledge too large for one context
  across agents.
- MACGen, arXiv 2608.25457: agents receive "only structured artifacts from upstream stages" rather than full dialogue histories,
  which supports a structured context object over passing everything along.
- Helmi, "Modeling Response Consistency in Multi-Agent LLM Systems: A Comparative Analysis of Shared and Separate Context
  Approaches", arXiv 2504.07303.
- Chan et al., "Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks", WWW '25, arXiv 2412.15605.
- Ali, "Beyond RAG: Context-Aware" (Context-Augmented Generation), InfoQ, 2026-04-02,
  https://www.infoq.com/articles/beyond-rag-context-aware/.

### First steps

1. Pick one long-input task (for example, a whole guidance document) and collect 5 to 10 dev examples.
2. Define the context object, the per-agent write and the ledger schemas in `src/crl_bench/schemas.py`, with tests.
3. Build a two-level version (root plus section agents) with the context manager, through the existing provider and run store,
   so records are cached and hashed like the other tasks.
4. Run it on the dev examples on Explorer and compare with the single-call baseline, including the prefix-cache hit rate, before
   adding more levels.
