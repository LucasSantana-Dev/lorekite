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

CI runs three things on every PR (`.github/workflows/eval.yml`):

```bash
venv/bin/python diff_pack_test.py       # unit tests
venv/bin/python eval/test_harness.py    # eval harness self-tests
bash eval/check.sh                      # retrieval regression gate
```

The eval gate is the important one: it scores Hit@1/3/5 + MRR on
`eval/dataset-public.jsonl` against a frozen baseline and fails on a >5pp
regression. If your change intentionally shifts retrieval quality, say so in
the PR and include before/after numbers from:

```bash
venv/bin/python eval/run.py --dataset eval/dataset-public.jsonl --label my-change
```

Never tune against the holdout set; `eval/holdout-policy.md` explains the
discipline.

### Diagnose a red eval without moving the baseline

The standing gate indexes the changing source tree. For an indexer or retrieval
change, run a paired diagnostic before deciding whether the engine or its
corpus changed the result:

```bash
venv/bin/python eval/paired.py --base origin/main --candidate HEAD \
  --output eval/results/paired.json
venv/bin/python eval/test_paired.py
```

Both refs must already exist locally and be trusted committed code. The runner
resolves their commit IDs once, freezes the baseline public training questions
and evaluator, then compares the baseline and candidate engines over the same
baseline Git archive. It also indexes the candidate archive with the candidate
engine. The output includes separate engine and moving-corpus metric deltas,
per-case rank changes, dataset hash, commit IDs and dependency versions. A
cached embedding model is required (offline); pass `--model` an absolute model
snapshot path to pin the exact weights. No local modifications, untracked
files, Git history, private sources or holdout cases are indexed. Every run
uses a temporary HOME and RAG database.

This is an explanatory diagnostic, not a new gate or an exemption from
`eval/check.sh`. Report both comparisons even if the corpus-only change is
unfavorable. Do not change the baseline or threshold to make a red PR pass.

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
