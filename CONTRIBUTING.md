# Contributing to sqlrecall

Thanks for considering a contribution. Issues and PRs are welcome; the ones
we want most right now:

- A real **cross-tool benchmark** (see
  [How it compares](README.md#how-it-compares) and
  [BENCHMARK.md](BENCHMARK.md#methodology--honest-limitations))
- Support for **more embedding models**
- **Non-Claude MCP client examples** (Codex, Cursor, anything MCP)

## Dev setup

```bash
git clone https://github.com/LucasSantana-Dev/sqlrecall && cd sqlrecall
python3 -m venv venv && venv/bin/pip install -e .

cp sources.yaml.example sources.yaml   # works as-is: indexes this repo
venv/bin/sqlrecall-build
venv/bin/sqlrecall-query "how does rerank policy work"
```

First build downloads `intfloat/multilingual-e5-small` (~120MB); everything
after runs offline.

## Tests and the eval gate

The retrieval job runs two **blocking, paired comparisons**. The reference
engine and fixed corpus both come from `9c5b02858c4e5dfb8cfea05a8197c07be453c216`,
the main tip when this contract was proposed. The reference is independent of
the PR and remains pinned across merges. Changing it requires separate review.

| Corpus | Reference engine | Candidate engine | Decision |
|---|---|---|---|
| Reference archive | base_fixed | candidate_fixed | Fail for any loss over 5 percentage points |
| Candidate archive | base_moving | candidate_moving | Same rule, checked independently |

Both engines on the fixed archive must also stay within **5pp of the
historical baseline on every metric**, even if they degrade equally. Hit@1
therefore needs at least 35 of 42. The moving archive has no historical
floor. Its paired check still blocks regressions.

Each engine rebuilds its own index on exactly the same input files as its
peer. This tests discovery, chunking and fast retrieval together. The four
metrics are MRR and Hit@1/3/5, rounded to three decimals by the reference
evaluator. Exactly five points is allowed. Gains cannot cancel a loss on
another metric or corpus. This checks aggregate regression against the
pinned engine. It cannot guarantee that individual questions, absolute
quality, a user's corpus or the default cross-encoder are unchanged.

**Rolling diagnostic.** Compare candidate_moving separately against
`eval/baseline-public-train.json` and warn on the same threshold. Also compare
candidate_fixed with candidate_moving to show corpus drift. Review all
per-case losses, even with green paired checks. The historical numbers stay
in [BENCHMARK.md](BENCHMARK.md). The existing `bash eval/check.sh` remains
a strict historical check for an existing local index and nightly rebuilds.

### Reproduce on a trusted checkout

Use a full Git checkout, one environment with requirements.txt installed
and the cached intfloat/multilingual-e5-small snapshot at
`614241f622f53c4eeff9890bdc4f31cfecc418b3`. CI primes this public snapshot
on cold runners. Evaluation runs offline. Run only trusted revisions on
your machine. Temporary homes isolate data settings, not arbitrary code.

```bash
venv/bin/python eval/test_pair_inputs.py
venv/bin/python eval/test_contract.py
venv/bin/python eval/contract.py --candidate HEAD --output eval/results/contract-report.json
```

The runner requires a new output path. Missing snapshots, input changes,
incomplete rankings and empty indexes fail. Each question needs an indexed
target in its scope (any declared alternative suffices). Missing the top five
affects scoring only. CI requires both generated JSON files, rechecks the
archives, traces, ranks, metrics and comparisons before upload, and fails if
evidence validation or upload fails. CI uploads `contract-report.json`
and a standalone `rolling.json` even on a measured regression. The report
records both commits, sorted file hashes, model hashes, dependency versions,
ordered chunk identities and text/vector hashes, per-case ranks and top-five
scores as exposed by search. The input manifest is a Git archive named
`sqlrecall`. No local edits, untracked files, personal sources or commit
history are indexed. The original 42 queries only use code and repo-readme.
Both engines use the same reference evaluator, dataset and model in the
same Python environment. Dependencies are shared within a run, not locked
across dates or platforms. An indexer change can legitimately alter the
chunk manifest, which is recorded separately from the source manifest.

Never tune against the holdout set; `eval/holdout-policy.md` explains the
discipline.

## Code style

- Python >= 3.10, stdlib-first. New runtime dependencies need a strong
  justification (the current list is 4 packages; keeping install light is a
  feature).
- Flat module layout (top-level `.py` files); match the existing style of the
  file you touch.
- Retrieval behavior changes need a rationale comment near the code and
  measured eval numbers in the PR, mirroring the existing inline
  "measured +X.Xpp" comments.

## Commits and PRs

- Conventional commits: `feat:`, `fix:`, `docs:`, optional scope like
  `fix(eval): ...`.
- Keep PRs focused: one behavior change per PR, eval numbers where relevant.
- For security issues, do not open a PR or issue; see
  [SECURITY.md](SECURITY.md).
