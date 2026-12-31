#!/usr/bin/env python3
"""Query the LoreKite index with hybrid BM25 + cosine retrieval.

Auto-scopes to the current repo when invoked from inside a configured repo,
unless `--scope-repo all` is passed. `--scope` still filters by source_type.

Examples:
  query.py "how does the retry queue work"
  query.py --top 8 --scope code,docs "startup timeout handling"
  query.py --scope-repo myrepo "internal notify endpoint"
  query.py --format json "..."
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import retrieval
from model_errors import EmbeddingPolicyError
from retrieval import search


def rerank_policy(scope_types: list[str] | None, override: bool | None = None) -> bool | None:
    """Only delegate proven code/standards scopes to retrieval's automatic policy."""
    if not scope_types or any(t not in ("code", "workstation-code", "standards") for t in scope_types):
        return False  # unrestricted and mixed searches can include memory
    if override is not None:
        return override
    # Explicit off suppresses the weak-query auto trigger. Selective code
    # opt-in remains independent, as in retrieval._decide_rerank.
    if not retrieval.RAG_CODE_RERANK and os.getenv("RAG_RERANK", "").lower() in ("off", "0", "false"):
        return False
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", help="natural-language question")
    ap.add_argument("--require", help="only return chunks containing this whole word (case insensitive)")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--scope", default="", help="comma-separated source types")
    ap.add_argument(
        "--scope-repo",
        default="",
        help="comma-separated repo names, or 'all' to disable cwd scoping",
    )
    ap.add_argument("--format", choices=["text", "json"], default="text")
    ap.add_argument("--snippet", type=int, default=400,
                    help="max chars of chunk text per hit — token-thrift default; --full overrides")
    ap.add_argument("--full", action="store_true",
                    help="emit full chunk text (default truncates each hit to --snippet chars)")
    ap.add_argument(
        "--rerank",
        choices=["on", "off", "auto"],
        default="auto",
        help="cross-encoder reranker (code/standards only, auto follows environment)",
    )
    ap.add_argument("--fast", action="store_true", help="disable reranker for speed")
    args = ap.parse_args()
    rerank = None
    if args.require is not None:
        try:
            retrieval.required_word(args.require)
        except ValueError as exc:
            ap.error(str(exc))
        if not args.full and args.snippet < len(args.require) + 2:
            ap.error("--snippet must fit --require and two omission marks")
    if args.rerank == "on":
        rerank = True
    elif args.rerank == "off" or args.fast:
        rerank = False

    scope_types = [s.strip() for s in args.scope.split(",") if s.strip()] or None
    if args.scope_repo == "all":
        scope_repos = ["all"]
        cwd = None
    elif args.scope_repo:
        scope_repos = [s.strip() for s in args.scope_repo.split(",") if s.strip()]
        cwd = None
    else:
        scope_repos = None
        cwd = None  # let cwd_repo() detect

    try:
        results = search(
            args.query,
            top=args.top,
            require=args.require,
            scope_types=scope_types,
            scope_repos=scope_repos,
            cwd=cwd,
            rerank=rerank_policy(scope_types, rerank),
        )
    except EmbeddingPolicyError as exc:
        print(f"LoreKite: {exc}", file=sys.stderr)
        return 1

    if not args.full:  # token-thrift: truncate per-hit text unless --full (C2 card retrieval)
        for r in results:
            t = r.get("text", "")
            if len(t) > args.snippet:
                r["text"] = retrieval.snippet(t, args.query, args.snippet, require=args.require)

    if args.format == "json":
        print(json.dumps(results, indent=2))
        return 0

    if not results:
        print("(no matches)")
        return 1
    for r in results:
        tag = f"{r['source_type']}"
        if r.get("repo"):
            tag += f"/{r['repo']}"
        if r.get("symbol"):
            tag += f"::{r['symbol']}"
        print(
            f"#{r['rank']}  rrf={r['rrf']} cos={r['cos']} bm={r['bm25']}  [{tag}]  {r['path']}:{r['start_line']}-{r['end_line']}"
        )
        snippet = r["text"].replace("\n", " ")
        print(f"   {snippet}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
