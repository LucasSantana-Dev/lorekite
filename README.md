# LoreKite

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/LucasSantana-Dev/lorekite?style=flat)](https://github.com/LucasSantana-Dev/lorekite/stargazers)
[![MCP](https://img.shields.io/badge/MCP-server-6b5ce7)](https://modelcontextprotocol.io)

Agent memory and code recall in one local SQLite file. No services, no cloud.
BM25 + dense embeddings fused with Reciprocal Rank Fusion, an optional cross-encoder reranker, and an MCP server so coding agents
(Claude Code, Codex, anything MCP) can recall your notes, decisions, docs, and
code instead of guessing.

Pairs with session-memory tools like
[ai-memory](https://github.com/akitaonrails/ai-memory): they remember what
happened, LoreKite finds what was written down.

**Upgrading from SQLRecall?** See [Migration](#migration) before installing.
The integration IDs still use `sqlrecall`.

**[Why this exists](#why-this-exists)** · **[Quickstart](#quickstart)** ·
**[MCP server](#mcp-server-agent-integration)** ·
**[What gets indexed](#what-gets-indexed)** · **[Evaluation](#evaluation)** ·
**[How it compares](#how-it-compares)** · **[Configuration](#configuration)**

## Why this exists

Agent harnesses accumulate knowledge: memory notes, ADRs, plans, standards,
handoffs, and the code itself. The useful answer to most questions is already
written down somewhere. LoreKite indexes all of it into one local SQLite file
and answers "what did we decide about X / where did we handle Y" in a single
query, with `path:line` citations.

LoreKite is the retrieval engine that came out of a year of running AI coding
agents daily — most recently distilled from
[forgekit](https://github.com/LucasSantana-Dev/forgekit), an AI dev toolkit for
coding agents. Every design choice below was forced by a real failure mode in
that daily use, not picked off a paper.

Design choices that fell out of a year of measured iteration (see
`eval/holdout-policy.md` and inline rationale comments):

- **Hybrid by default.** BM25 catches identifiers and exact terms; embeddings
  catch paraphrase. RRF fusion beats either alone on mixed corpora.
- **Code-aware tokenization.** camelCase/snake_case sub-tokens on both corpus
  and query sides ("create player" matches `createPlayer`). Measured +2.8pp
  code / +3.2pp overall.
- **Symbol-definition boost.** Chunks whose defined symbol matches a query
  identifier get a rank-0 signal (+2.8pp code, zero regressions).
- **Selective reranking.** Cross-encoder rerank helps code and standards,
  *hurts* memory recall (measured -10.5pp). The rerank policy is scope-aware;
  memory is never reranked.
- **Contextual chunk prefixes.** Every chunk embeds with a
  `type | repo | file | symbol` header, not raw text.
- **Freshness without wall-clock.** Optional recency prior for memory scope,
  deterministic (reference = max mtime among candidates), so evals stay
  reproducible.

## Quickstart

Use Git and Python 3.10+ in a POSIX shell. Install the pinned LoreKite 1.2.0
source in a fresh virtual environment and activate it in each new shell. Choose one route.

**Linux x86_64 CPU only** (tested on Debian 13 with uv and Python 3.12).
Start in an empty directory. Install the CPU build first, then keep its
local version pinned while resolving the rest from PyPI.

```bash
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'
uv pip install "git+https://github.com/LucasSantana-Dev/lorekite.git@3f93ea1fd6024c744f822de60944316261749014" 'sentence-transformers==5.7.0' 'torch==2.16.0+cpu'
uv pip check
python -c 'import torch; assert torch.version.cuda is None and torch.__version__.endswith("+cpu")'
lorekite-build --help
```

For a checkout, substitute `-e .` for the Git URL in the second install
from the repository root. These pins cover the runtime pair, not every
transitive package.

**Standard pip install** (e.g. macOS, may pull GPU dependencies on Linux)

```bash
python3 -m venv "$HOME/.venvs/lorekite"
. "$HOME/.venvs/lorekite/bin/activate"
python -m pip install "git+https://github.com/LucasSantana-Dev/lorekite.git@3f93ea1fd6024c744f822de60944316261749014"
lorekite-build --help
```

The help command creates `~/.sqlrecall/sources.yaml` if missing (or uses
your configured `RAG_HOME`). Edit it to select your sources before indexing.
Installation and the first download of `intfloat/multilingual-e5-small`
require network access. Use `--fast` to skip the optional reranker download.

```bash
lorekite-build
lorekite-query --fast "how do we handle retry timeouts"
```

### First use and offline cache

The embedding loader may contact Hugging Face for metadata even when the
weights exist. If the Hub returns HTTP 429, respect `Retry-After` and wait
before retrying. The source diagnostic for a surfaced 429 postdates the
Quickstart pin. It cannot recover missing files or identify errors whose
HTTP status was discarded upstream.

To stage E5 once while online in the activated environment, run the following.
Skip this step if you already have the complete snapshot.

```bash
hf download intfloat/multilingual-e5-small --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 \
  --include '*.json' 'model.safetensors' 'sentencepiece.bpe.model' 'README.md'
```

Keep the cache including its blobs, tokenizer, configuration and pooling
files. Use the absolute snapshot directory printed above for build and query.
Set the same variables in the MCP server environment before starting it.

```bash
export RAG_MODEL=/absolute/path/to/snapshot
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
lorekite-build
lorekite-query --fast "how do we handle retry timeouts"
```

<details>
<summary>Prefer a local checkout instead? (contributing, editing the source)</summary>

```bash
git clone https://github.com/LucasSantana-Dev/lorekite && cd lorekite
python3 -m venv venv && venv/bin/pip install -e .

venv/bin/lorekite-build
venv/bin/lorekite-query "how do we handle retry timeouts"
```

</details>

## Migration

LoreKite 1.2.0 uses the distribution name `lorekite`. Install in a fresh
environment. The `sqlrecall` and `shelfmark-rag` distributions share Python
modules and scripts with LoreKite, so installing them together can overwrite
files. Point any absolute client paths at the new environment, then restart
your clients. Keep the previous environment for rollback.

- Use `lorekite-build`, `lorekite-query`, `lorekite-mcp`, `lorekite-purge`,
  `lorekite-hook` and `lorekite-autohook`. All six `sqlrecall-*` equivalents
  remain available, along with `shelfmark-build`, `shelfmark-query`,
  `shelfmark-mcp` and `shelfmark-purge`.
- Keep existing Python imports, `RAG_*`, `SQLRECALL_*` and
  `CLAUDE_RAG_AUTORECALL` settings. The data directory remains
  `~/.sqlrecall`, falling back to `~/.shelfmark` if only that directory exists.
  Keep `sources.yaml`, `clients.json` and indexes in place. The rename needs
  no rebuild. For indexes predating Python tool discovery, run
  `lorekite-build --incremental path/to/affected.py` for affected files.
- Keep the `sqlrecall` plugin, marketplace and MCP identifiers. Existing
  hooks and MCP configurations use compatible aliases. Register the server
  only once.

### Refreshing shell scripts after upgrading

Existing rows do not gain top-level shell code automatically. To pick up
directives around functions, run
`lorekite-build --incremental path/to/script.sh path/to/helper.bash`
with the affected configured files, including unchanged scripts and
`.zsh` files. If you cannot identify all affected paths, review your
configured sources and run `lorekite-build` once for a full rebuild.
The existing 4,000-character storage limit can truncate a single long
line. The encoder's token limit can shorten the text it embeds further.

### Upgrading an index with nested checkouts

If you previously indexed a repository containing another checkout or linked
worktree, **run `lorekite-build` once for a full rebuild** after upgrading.
LoreKite does not migrate existing rows automatically. Until the rebuild,
CLI searches scoped to the parent can return files from the child, even
when auto-recall filters them out. `lorekite-build --incremental` updates
only the paths you supply and can leave other rows under the wrong repository.

For auto-recall, a configured alias must resolve to the Git checkout root
and preserve its basename. For example, `/alias/orders` can point to
`/projects/orders`. Register the checkout only once and use a unique basename.

## Claude Code plugin

One install wires the MCP server, auto-recall, reindex on write, and session
capture with handoffs. Follow the [Quickstart](#quickstart) first, then
launch Claude Code from the activated shell so the plugin can find the
`sqlrecall-*` aliases installed by LoreKite.

```
/plugin install sqlrecall --marketplace LucasSantana-Dev/lorekite
```

On Claude Code older than 2.1.275, add the marketplace first with
`/plugin marketplace add LucasSantana-Dev/lorekite`, then
`/plugin install sqlrecall@sqlrecall`. `SQLRECALL_CAPTURE=off` and
`CLAUDE_RAG_AUTORECALL=off` turn the capture and recall parts off.

## MCP server (agent integration)

Without the plugin, register the server yourself:

```jsonc
// e.g. Claude Code: .mcp.json or ~/.claude.json
{
  "mcpServers": {
    "sqlrecall": {
      "command": "lorekite-mcp"
    }
  }
}
```

If your client runs outside the activated shell, use the absolute path
printed by `command -v lorekite-mcp` as the `command` value.

The two search tools are listed below. The three default handoff tools are covered in [Session capture and handoffs](#session-capture-and-handoffs).

- `rag_query` — full-corpus hybrid search (code, docs, commits, notes).
  Auto-scopes to the repo your agent is working in. For an explicit search
  across repos, use `scope_repos=["all"]` or `lorekite-query "topic" --scope-repo all`.
  Both keep the process's client-layer restrictions.
- `search_knowledge` — cross-project search over durable knowledge only
  (memory/standards/plans/handoffs/adrs; configurable via
  `RAG_KNOWLEDGE_SCOPE`). Never reranked, by measurement.

**Optional lexical filter (source checkout only).** The Quickstart Git
pin predates this feature. Use a checkout containing the filter for both
the CLI and server, then restart the MCP client. Check each interface
you use before relying on it.

- Run `lorekite-query --help` and confirm it lists `--require`. Older
  clients reject the option.
- Call `tools/list` on the running MCP server. Find `rag_query` and check
  that `inputSchema.properties.require` is present. Older servers can
  silently ignore the argument and return unfiltered results.

After confirming support, try
`lorekite-query --fast --require Redis "Como configurar o cache Redis?"`
or pass `{"query":"Como configurar o cache Redis?", "require":"Redis"}` to
`rag_query`. The filter scans scoped text before ranking and keeps
the word visible in snippets. It accepts one whole word (1–256 letters,
digits or underscores, ignoring case). It returns no hits if the word is
absent. A mention alone cannot establish that the source answers the
question. The filter does not translate Portuguese or resolve paraphrases.
Omit it for ordinary semantic search.

`examples/claude-code/recall-hooks.json` wires the full loop with one
command, `sqlrecall-autohook` (an alias of `lorekite-autohook`), that runs the same on macOS, Linux and Windows:
automatic recall on eligible prompts (`recall`, UserPromptSubmit), incremental reindex
when the agent writes a file that matches `sources.yaml` (`reindex`,
PostToolUse), and drift reindex plus the weekly report at session start
(`drift`, `report`). Recall runs synchronously. Reindexing and report
generation run in the background. The `.sh` files next to it are
thin bash wrappers for setups that already point at them, and
`rag-nightly-rebuild.sh` adds a nightly rebuild with an eval regression gate.

Automatic recall uses the same strict rule for shared and personal projects.
The event must include an absolute `cwd` in the hook process's Git checkout.
Configure that checkout under `repos` with an absolute path and a unique
directory name other than `all`. Linked worktrees need their own entry.
Only existing files in that checkout and client scope can supply hints.
Missing or ambiguous project context yields no hints. Use explicit search
for cross-project notes, commit records or other non-file results.

## Session capture and handoffs

One command, called from each agent's lifecycle hooks, records what a session
did and passes a baton to the next session in the same project, across
harnesses (start in Claude Code, continue in Codex or OpenCode):

```bash
lorekite-hook --agent claude-code --event session-start   # reads the hook JSON on stdin
```

- **Capture.** Prompts, tool calls (name, target, pass/fail, short output) and
  the last reply of each turn go to a SQLite store next to the index
  (`index.memory.sqlite`, or `index.client-<slug>.memory.sqlite` under a
  client's roots). Secret-shaped strings are redacted and bodies capped at
  16 KiB before anything is written. A cwd under a purged client is never
  captured. Zero LLM calls.
- **Automatic handoff.** Every `stop` refreshes one open handoff per session:
  last request, last reply, files edited, recent commands with failures.
- **Delivery.** At `session-start` the newest open handoff from another session
  in the project (worktrees count as their main checkout) is claimed once and
  printed, fenced as untrusted data; Claude Code and Codex add that output to
  the new session's context. Written handoffs win over automatic ones;
  claiming an automatic one expires the older automatic ones. Open handoffs
  expire after `SQLRECALL_HANDOFF_TTL_DAYS` (14).
- **MCP tools.** `handoff_begin` (leave a written handoff), `handoff_list`,
  `handoff_accept`. The layer always comes from the server process, never
  from a tool argument.
- [Structured MCP handoffs](examples/handoff/mcp.md) are opt-in. They use a
  separate queue with recoverable claims, acknowledgements and explicit closure.

Adapters: `examples/claude-code/capture-hooks.json` (merge into
`settings.json`), `examples/codex/hooks.json`, and
`examples/opencode/sqlrecall.ts` (plugin, not yet run against a live
OpenCode). `SQLRECALL_CAPTURE=off` disables capture;
`SQLRECALL_HANDOFF_ON_START=off` keeps capture but skips delivery.
`lorekite-purge <client>` drops the client's memory store with its index.

## What gets indexed

`sources.yaml` declares everything (see `sources.yaml.example`):

| kind | what |
|------|------|
| `repos` | source code (py/ts/js/sh, symbol-aware chunking), `docs/**`, README, CHANGELOG, root `DECISIONS.md` (scope `adrs`), `docs/specs/**`, roadmap, last 180d of commit messages |
| `sources` | arbitrary markdown globs, each under a free `type` label you filter on at query time |
| `code_globs` | loose scripts outside any repo |

Incremental reindex (`indexer.py --incremental <files>`) keeps writes cheap;
`session_chunker.py` can additionally index agent session transcripts.

### With Claude Code's auto memory

Claude Code already writes durable notes as one-fact markdown files with a
`MEMORY.md` index. Let it keep writing them, and let LoreKite search them
across every project:

1. Point auto memory at one vault for all projects, in `~/.claude/settings.json`:
   `"autoMemoryDirectory": "~/notes/memory"`. This replaces per-project
   symlinks from `~/.claude/projects/<project>/memory`, which sync tools tend
   to break.
2. Index that vault as memory in `sources.yaml`:
   `- {type: memory, glob: ~/notes/memory/**/*.md}`.
3. Wire `lorekite-autohook reindex` (above) so notes Claude writes are
   searchable right away.

Freshness for memory notes comes from the frontmatter `modified` stamp that
auto memory writes, falling back to the file mtime, so a note copied or synced
from another machine keeps its age. The weekly report flags a `MEMORY.md` over
Claude Code's load limit (200 lines or 25KB), since entries past it are
dropped at session start.

## Evaluation

The eval harness is the part most RAG setups skip. `eval/run.py` scores
Hit@1/3/5 + MRR per scope against a JSONL dataset; `eval/check.sh` gates any
change at >5pp regression vs a frozen baseline; `eval/holdout-policy.md`
documents the train/holdout discipline (the holdout set is never used for
tuning — numbers quoted from it are honest).

This repo ships a public, reproducible dataset (`eval/dataset-public.jsonl`)
whose queries target this repository's own code and docs:

```bash
venv/bin/python indexer.py                 # index this repo (sources.yaml.example works as-is)
venv/bin/python eval/run.py --dataset eval/dataset-public.jsonl --label mine
```

Benchmark results and methodology: [BENCHMARK.md](BENCHMARK.md).

To evaluate on YOUR corpus, write ~50 `{"query", "expect_path_contains",
"expect_scope"}` lines, freeze a fifth of them as holdout, and wire
`eval/check.sh` into your nightly rebuild. That regression gate is what keeps
retrieval quality from silently rotting as the corpus grows.

## How it compares

No cross-tool benchmark exists yet (see [Methodology & honest
limitations](BENCHMARK.md#methodology--honest-limitations) — we'd genuinely
like to see one run). Qualitative trade-offs, no fabricated numbers:

| Option | When to pick LoreKite instead | Why |
|---|---|---|
| **mem0** (managed, cloud-first memory layer) | You want full local data ownership and cross-repo search | One SQLite file, zero setup, MCP native. mem0 adds a hosted service you may not need |
| **Letta / MemGPT** (stateful agent framework) | You want a retriever, not a framework | Standalone tool that plugs into any MCP client; Letta expects you to adopt its agent runtime |
| **Zep** (hosted conversation memory) | You want permanent, local, cross-repo recall, not just chat threads | Single machine, no hosted dependency; Zep targets conversation history, not code/docs |
| **Cursor / Continue / Cody built-in indexing** | You want search outside one editor, or from a non-IDE agent | Runs anywhere MCP runs; editor-built-in indexes don't leave the editor |
| **DIY LangChain + Chroma/Weaviate** | You want hybrid retrieval and an eval gate without wiring it yourself | Reranking, RRF fusion, and `eval/check.sh` regression gates ship in the box |
| **Claude Code's built-in project memory** | You want hybrid (lexical + semantic) search across repos, not one workspace | File-based single-workspace memory has no ranking and no cross-repo scope |
| **Chroma / Weaviate raw, or Pinecone** (no framework) | You want zero infrastructure to stand up | One SQLite file vs. a vector DB service + embedding pipeline + glue code |
| **grep / ripgrep** | You need paraphrase recall, not just exact substrings | Lexical-only; LoreKite fuses BM25 with embeddings so "retry timeout" also matches "backoff on failure" |

Pick a hosted vector DB when you need multi-tenant scale across millions of
documents — that's a different problem than agent recall over your own repos.

Want to measure and improve retrieval ranking quality on your own pipeline,
independent of any specific agent? [hitgate](https://github.com/LucasSantana-Dev/hitgate)
provides label-free regression testing for hybrid retrievers. LoreKite and
hitgate share a common hybrid-retrieval foundation (BM25 + embeddings + RRF)
but serve complementary use cases: LoreKite for zero-setup agent memory with
MCP integration, hitgate for ranking evaluation and quality gates on any
retriever you already have.

## Configuration

All optional — see `.env.example` for the full list. Highlights:

| var | default | effect |
|-----|---------|--------|
| `RAG_HOME` | `~/.sqlrecall` | data dir (index, sources.yaml) |
| `RAG_MODEL` / `RAG_DIM` | e5-small / 384 | embedding model |
| `RAG_BM25_WEIGHT` | 1.5 | >1 favors lexical match |
| `RAG_RERANK` | unset | CLI and MCP queries follow auto when unset. Set `on` to force eligible scopes or `off` to suppress auto |
| `RAG_RERANK_AUTO` | on | rerank weak/ambiguous queries in eligible scopes |
| `RAG_CODE_RERANK` | off | independently enable eligible scopes (benchmark with bge-reranker-v2-m3, +4.9pp, ~2.2GB) |
| `RAG_QLOG` | off | local query telemetry (powers `report.py`) |
| `RAG_CLIENT` | from cwd | active client layer; `none` = general only |

Only searches restricted to `code`, `workstation-code`, or `standards` are
eligible in the CLI and `rag_query`. Set both `RAG_RERANK=off` and
`RAG_CODE_RERANK=off` to skip the reranker even on weak matches.
The CLI can explicitly override the environment with `--rerank on` or
`--rerank off` for eligible scopes. MCP callers cannot force it on.

### Client layers

If you work for more than one client, keep each client's business knowledge
out of the index every session reads. Declare clients in `sources.yaml`:

```yaml
clients:
  acme:
    roots: [~/dev/acme-app, ~/notes/acme]
```

- Files under a client's `roots`, or with `client: acme` in their frontmatter
  (top level or under `metadata:`), are indexed into that client's own file
  (`index.client-acme.sqlite`), never the general index. `client: none` keeps a
  note general even inside a root (logged at index time). Once a `client` key
  is present, anything else (unknown slug, list, empty, broken YAML) skips the
  file instead of sending it to general.
- A query reads the general index plus the **active** client's file only. The
  active client comes from the process (`RAG_CLIENT`, or the process cwd under
  a client root), never from a tool-call argument, so an agent cannot switch
  itself into another client's layer.
- Session transcripts are routed by the cwd they recorded. Known limit: a
  session started outside every client root that then reads a client's files
  is indexed as general. Start client sessions inside the client's root, or
  leave `session_chunker.py` off.
- BM25 is scored per file, so one client's vocabulary never shapes another's
  term statistics; results are then ranked together. With no clients declared,
  ranking is unchanged.
- A client's data lives only in its file and its `index.client-<slug>.backup-*`
  snapshots. Removing a client from `sources.yaml` while its file still exists
  stops the next build (its untagged files would otherwise land in general):
  archive or remove the file and its `sources` globs first. The last build's
  clients are recorded in `$RAG_HOME/clients.json`, so this also holds for a
  client with a custom `db:` path.
- Upgrading from a version without client layers: run one full rebuild.
  Chunks now store the resolved path, and rows written before keep the old
  spelling until rebuilt.
- Root matching ignores case on macOS/Windows (`str.casefold`, close to but
  not exactly the file system's own folding).

To offboard a client, purge before removing it from `sources.yaml`:

```bash
lorekite-purge acme --lexicon acme-terms.txt                       # dry run: what would go
lorekite-purge acme --apply --archive age1... --lexicon acme-terms.txt
```

The purge streams the client's index, its backups and its query-log rows into
one [age](https://age-encryption.org)-encrypted archive (never plaintext on
disk). Then it deletes them and scrubs any residue of the client from the
general index and its backups with `secure_delete` + `VACUUM`, so nothing
survives in free pages or the WAL. It then checks that the lexicon's canary
terms appear nowhere in the raw bytes of what remains. Notes under the
client's roots tagged `client: none` (lessons you decided are general) are
kept. `--no-archive` deletes without an archive. A tombstone keeps later
builds from routing the client's files into general if its globs stay.
Source files are never touched.

## Contributing

Issues and PRs welcome — especially a real cross-tool benchmark (see [How it
compares](#how-it-compares)), support for more embedding models, or
non-Claude MCP client examples. If LoreKite saves your agent a guess, a star
helps others find it.

## License

MIT
