"""Shared retrieval logic: hybrid BM25 + cosine with Reciprocal Rank Fusion.

Loaded once per process (sqlite read + tokenize) and cached by scope signature.
"""
from __future__ import annotations

import atexit
import os
import re
import sqlite3
import sys
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from model_errors import explain_embedding_policy

from config import DIM, MODEL_NAME, QLOG, ROOT, RepoScope, active_client, query_dbs
from config import CURATED_REPOS as REPO_ROOTS

RRF_K = 60
BM25_WEIGHT = float(os.environ.get("RAG_BM25_WEIGHT", "1.5"))  # >1 favors lexical (code) match
# Iter 2 lever (memory-first plan): gentle recency prior for memory-scope chunks only.
# Added at RRF-fusion time as a tie-break (NOT a rerank — memory is never reranked), scaled
# to one rank-step so fresh memory wins close calls without dominating relevance. Reference =
# max mtime among memory candidates (no wall-clock call -> eval-deterministic). Default 0 (off);
# the memory-first sweep tried {0.05, 0.10, 0.20}. Improves live autorecall freshness.
RAG_RECENCY_WEIGHT = float(os.environ.get("RAG_RECENCY_WEIGHT", "0"))
RECENCY_HALF_SECONDS = 90 * 86400.0  # linear decay window: notes 90d older than the freshest fade to 0

HOME = Path.home()

_TOKEN_RE = re.compile(r"[A-Za-z_][\w$]{1,}")
_SUB_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z][a-z]+|[a-z]+|[A-Z]+|\d+")
_SYM_STOP = {"where","what","when","does","with","from","this","that","which","used","call","calls","file","files","function","defined","definition","class","interface","type","setup","how","are","the","and","for","into","across","handler","implementation","usage","schema"}
_model = None
_reranker = None
# Serializes lazy loader paths (_get_model/_get_reranker/_load cache-miss) so a
# query arriving while the MCP server's prewarm thread is still loading blocks
# instead of double-loading multi-GB models (measured: 80s query + swap storm).
_loader_lock = threading.Lock()
# Publish the stamp and corpus together, per database and scope.
_cache: dict[tuple, tuple[tuple, tuple[list[dict], np.ndarray, BM25Okapi]]] = {}


# data_version values are comparable only on the same connection. Each new
# observer gets a unique token, including after an error or file replacement.
_observer_lock = threading.Lock()
_observers: dict[Path, tuple[tuple, object, sqlite3.Connection]] = {}


def _forget(db: Path) -> None:
    entry = _observers.pop(db, None)
    if entry:
        entry[2].close()


def _close_observers() -> None:
    with _observer_lock:
        for db in list(_observers):
            _forget(db)


atexit.register(_close_observers)


def _before_fork() -> None:
    # Keep the lock until fork so no other thread can reopen a handle.
    _observer_lock.acquire()
    for db in list(_observers):
        _forget(db)


def _after_fork() -> None:
    global _loader_lock
    _loader_lock = threading.Lock()
    _observer_lock.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_observer_lock.release,
                        after_in_child=_after_fork)


def _open_reader(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True, timeout=10,
                           check_same_thread=False, isolation_level=None)


def _db_stamp(db: Path) -> tuple:
    # WAL frames can be visible on disk before SQLite publishes a commit.
    # Poll through a serialized, autocommit observer with no retained cursor.
    db = db.absolute()
    with _observer_lock:
        try:
            st = db.stat()
            identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            entry = _observers.get(db)
            if entry is None or entry[0] != identity:
                _forget(db)
                entry = _observers[db] = (identity, object(), _open_reader(db))
            _, token, conn = entry
            with closing(conn.execute("PRAGMA data_version")) as cursor:
                version, = cursor.fetchone()
            return token, version
        except FileNotFoundError:
            _forget(db)
            return ()
        except (OSError, sqlite3.Error):
            _forget(db)
            raise


# Reranker model. Override with RAG_RERANK_MODEL env var.
# Default kept on ms-marco-MiniLM-L-6-v2 (lightweight, fast, no download
# needed — already cached). Swap to "BAAI/bge-reranker-v2-m3" for +5-10pp
# Hit@5 once K3 LongMemEval baseline confirms the gain on this corpus.
RERANK_MODEL_DEFAULT = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", RERANK_MODEL_DEFAULT)

# Auto-rerank configuration for weak/ambiguous queries.
RERANK_AUTO = os.environ.get("RAG_RERANK_AUTO", "on").lower() in ("on", "1", "true")
RERANK_AUTO_THRESHOLD = float(os.environ.get("RAG_RERANK_AUTO_THRESHOLD", "0.35"))
RERANK_AUTO_MARGIN = float(os.environ.get("RAG_RERANK_AUTO_MARGIN", "0.08"))
# Selective reranking for code-scope queries (the measured weak spot). Code retrieval is
# lexical-dominant and the fused ranking often buries the right chunk at rank 6-20, where a
# strong cross-encoder recovers it. Validated 2026-06-15 (ADR 0011): selective
# bge-reranker-v2-m3 on code scope = +4.9pp code / +2.1pp overall vs the 0.693/0.557 floor;
# applying it to ALL scopes regressed memory/standards (net -1). Default OFF — the model is
# ~2.2GB and machine-local; enable (with RAG_RERANK_MODEL=BAAI/bge-reranker-v2-m3 + the model
# cached) only where present. Reranker failures fall back to the fused ranking (graceful).
RAG_CODE_RERANK = os.environ.get("RAG_CODE_RERANK", "off").lower() in ("on", "1", "true")


def _get_reranker():
    global _reranker
    if _reranker is None:
        with _loader_lock:
            if _reranker is None:
                from sentence_transformers import CrossEncoder

                _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def _get_model():
    global _model
    if _model is None:
        with _loader_lock:
            if _model is None:
                with explain_embedding_policy():
                    _model = _build_model()
    return _model


def _build_model():
    from sentence_transformers import SentenceTransformer, models

    try:
        return SentenceTransformer(MODEL_NAME)
    except TypeError as exc:
        if "embedding_dimension" not in str(exc):
            raise
        model_path = MODEL_NAME
        try:
            from huggingface_hub import snapshot_download

            model_path = snapshot_download(MODEL_NAME, local_files_only=True)
        except Exception:
            cache_root = Path.home() / ".cache" / "huggingface" / "hub"
            # Convert MODEL_NAME (intfloat/multilingual-e5-small) to cache path format
            cache_dir_name = "models--" + MODEL_NAME.replace("/", "--")
            snapshots = (
                cache_root
                / cache_dir_name
                / "snapshots"
            )
            candidates = [p for p in snapshots.glob("*") if (p / "config.json").exists()]
            if candidates:
                model_path = str(candidates[0])
        transformer = models.Transformer(model_path)
        pooling = models.Pooling(DIM, pooling_mode="mean")
        normalize = models.Normalize()
        return SentenceTransformer(modules=[transformer, pooling, normalize])


def _tokenize(text: str) -> list[str]:
    # Code-aware: whole identifier (lowercased) + camelCase/snake_case/dotted sub-tokens,
    # so natural-language queries ("create player") match symbol names ("createPlayer").
    # Applied to both corpus and query sides. Validated +2.8pp code / +3.2pp overall, 0 regressions.
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        out.append(tok.lower())
        subs: list[str] = []
        for piece in re.split(r"[_$]+", tok):
            subs.extend(_SUB_RE.findall(piece))
        subs = [s.lower() for s in subs if len(s) >= 2]
        if len(subs) > 1:
            out.extend(subs)
    return out


def _literal(query: str) -> tuple[str, bool]:
    """Return a code phrase and whether it needs an inline-code opener."""
    quoted = re.findall(r"`([^`\n]+)`", query)
    phrase = (quoted[0] if len(quoted) == 1 else query).strip()
    if not 3 <= len(phrase) <= 256 or "\n" in phrase or " " not in phrase:
        return "", False
    if len(quoted) == 1 or re.search(r" --?\w|[!=<>]=|[()]|^\./", phrase):
        return phrase, False
    # A bare command prefix is ambiguous. Require Markdown evidence.
    if re.fullmatch(r"[\w.-]+(?: [\w./-]+)+", phrase):
        return phrase, True
    return "", False


def _phrase_pattern(phrase: str, *, exact_only: bool = False) -> re.Pattern:
    if exact_only:
        # Promote only complete whitespace-delimited literals, optionally
        # enclosed in matching quotes or inline-code marks. Attached punctuation
        # may be part of a value. Leave ambiguous cases at the original prefix.
        return re.compile(r"""(?<!\S)(['"`]?)""" + re.escape(phrase) + r"\1(?!\S)")
    return re.compile(r"(?<![\w.-])" + re.escape(phrase) + r"(?![\w.-])")


def required_word(value: str) -> re.Pattern:
    if not isinstance(value, str) or not re.fullmatch(r"\w{1,256}", value):
        raise ValueError("require expects one word (1-256 letters, digits or underscores)")
    return re.compile(r"\b" + re.escape(value) + r"\b", re.IGNORECASE)


def snippet(text: str, query: str, limit: int, *, exact_only: bool = False,
            require: str | None = None) -> str:
    """Window within the cited chunk, budgeting both omission markers."""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…" if limit == 1 else ""
    phrase = _literal(query)[0] or query.strip()
    exact = None
    if require is not None:
        phrase = require
        exact = required_word(require).search(text)
    elif phrase and len(phrase) <= 256:
        exact = _phrase_pattern(phrase, exact_only=exact_only).search(text)
    # In automatically supplied context a shared word can surface a different
    # command. Keep the original prefix unless a literal needs a later window.
    if exact_only and (not exact or exact.end() <= limit):
        return text[:limit]
    pos = exact.start() if exact else -1
    if pos < 0:
        terms = {s.lower() for s in _TOKEN_RE.findall(query) if len(s) >= 4}
        # Prefer a line covering distinct terms over one long word in a heading.
        # Repetition adds no weight. Keep the first match on ties.
        best = (0, 0)
        for line in re.finditer(r"[^\n]+", text):
            hits = [m for m in _TOKEN_RE.finditer(line.group()) if m.group().lower() in terms]
            if hits:
                match = max(hits, key=lambda m: len(m.group()))
                score = (len({m.group().lower() for m in hits}), len(match.group()))
                if score > best:
                    best = score
                    pos, phrase = line.start() + match.start(), match.group()
        if pos < 0:
            return text[:limit - 1] + "…"
    if not exact_only:
        # A matching command name can fit the prefix while its flags do not.
        left = text.rfind("\n", 0, pos) + 1
        right = text.find("\n", pos + len(phrase))
        if right < 0:
            right = len(text)
        if right - left <= limit - 2:
            pos, phrase = left, text[left:right]
    if pos + len(phrase) <= limit - 1:
        return text[:limit - 1] + "…"
    start = max(0, pos - max(0, (limit - 2 - len(phrase)) // 2))
    if start + limit - 1 >= len(text):
        return "…" + text[-(limit - 1):]
    return "…" + text[start:start + limit - 2] + "…"


def _symbol_lookups(query: str) -> set[str]:
    """Reserve the definition bonus for identifiers and explicit lookups."""
    query = query.strip()
    lookups = set()
    tokens = list(_TOKEN_RE.finditer(query))
    for i, match in enumerate(tokens):
        token = match.group()
        if len(token) < 4 or token.lower() in _SYM_STOP:
            continue
        previous = tokens[i - 1].group().lower() if i else ""
        following = tokens[i + 1].group().lower() if i + 1 < len(tokens) else ""
        left = query[match.start() - 1] if match.start() else ""
        right = query[match.end():match.end() + 1]
        if (token == query
                or re.search(r"[_$0-9]|[a-z][A-Z]", token)
                or left == "." or right == "(" or left == right == "`"
                or previous in {"def", "function", "class", "interface"}
                or following in {"function", "class", "interface", "definition", "defined"}
                or (i >= 2 and previous == "of" and tokens[i - 2].group().lower() == "definition")):
            lookups.add(token.lower())
    return lookups


def _safe_cwd() -> str:
    """os.getcwd() raises FileNotFoundError if the server's cwd was deleted
    (e.g. launched from a later-pruned worktree); every tools/call then dies
    with '[Errno 2]' while the server still reports Connected. Fall back to
    HOME: matches no REPO_ROOT, so auto-scoping just disables."""
    try:
        return os.getcwd()
    except OSError:
        return str(HOME)


def cwd_repo(cwd: str | None = None) -> str | None:
    """Return the configured label. Unsafe matches must not become unscoped searches."""
    root = RepoScope(REPO_ROOTS).match(Path(cwd or _safe_cwd()))
    return root.name if root else None


def _load(db: Path, scope_types: list[str] | None, scope_repos: list[str] | None) -> tuple:
    key = (
        str(db),
        tuple(sorted(scope_types)) if scope_types else None,
        tuple(sorted(scope_repos)) if scope_repos else None,
    )
    entry = _cache.get(key)
    if entry is not None and entry[0] == _db_stamp(db):
        return entry[1]
    with _loader_lock:
        stamp = _db_stamp(db)
        entry = _cache.get(key)
        if entry is not None and entry[0] == stamp:
            return entry[1]
        # Stamp before reading so a concurrent write cannot bless old rows.
        corpus = _load_uncached(db, scope_types, scope_repos) if stamp else (
            [], np.zeros((0, DIM), dtype=np.float32), BM25Okapi([[""]]))
        _cache[key] = (stamp, corpus)
        return corpus


def _load_uncached(db: Path, scope_types: list[str] | None, scope_repos: list[str] | None) -> tuple:
    where: list[str] = []
    params: list[Any] = []
    if scope_types:
        where.append(f"source_type IN ({','.join('?' * len(scope_types))})")
        params.extend(scope_types)
    if scope_repos:
        where.append(f"repo IN ({','.join('?' * len(scope_repos))})")
        params.extend(scope_repos)
    sql = (
        "SELECT id, source_type, repo, language, symbol, path, start_line, end_line, text, embedding, mtime "
        "FROM chunks"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    # Stable last resort for equal scores, including after an incremental
    # delete/reinsert. SQLite row IDs depend on ingestion order.
    sql += " ORDER BY path, start_line, end_line, source_type, symbol, text"
    # A purged layer must never be recreated by a racing reader.
    with closing(_open_reader(db)) as conn:
        rows = conn.execute(sql, params).fetchall()
    if not rows:
        empty_meta: list[dict] = []
        empty_embs = np.zeros((0, DIM), dtype=np.float32)
        bm25 = BM25Okapi([[""]])
        return empty_meta, empty_embs, bm25
    embs = np.frombuffer(b"".join(r[9] for r in rows), dtype=np.float32).reshape(-1, DIM)
    meta = [
        {
            "id": r[0],
            "source_type": r[1],
            "repo": r[2],
            "language": r[3],
            "symbol": r[4],
            "path": r[5],
            "start_line": r[6],
            "end_line": r[7],
            "text": r[8],
            "mtime": r[10],  # r[9] = embedding blob; mtime appended last in SELECT
        }
        for r in rows
    ]
    tokens = [_tokenize(f"{m['symbol']} {m['text']}") for m in meta]
    bm25 = BM25Okapi(tokens)
    return meta, embs, bm25


def search(
    query: str,
    top: int = 5,
    scope_types: list[str] | None = None,
    scope_repos: list[str] | None = None,
    cwd: str | None = None,
    rerank: bool | None = None,
    require: str | None = None,
) -> list[dict]:
    word = required_word(require) if require is not None else None
    # transformers imports lazily below and does Path("src").resolve() at import
    # time, which raises ENOENT when the process cwd was deleted (pruned worktree).
    # Recover once here so every downstream relative-path use is safe.
    try:
        os.getcwd()
    except OSError:
        os.chdir(HOME)
    if not query.strip():
        return []
    if isinstance(scope_types, str):  # defensive: a bare string would char-explode in _load's IN(...)
        scope_types = [scope_types] if scope_types else None
    if scope_repos == ["all"]:
        scope_repos = None
    elif scope_repos is None:
        try:
            detected = cwd_repo(cwd)
        except (ValueError, OSError, RuntimeError):
            return []
        if detected:
            scope_repos = [detected]
    elif RepoScope(REPO_ROOTS).blocked.intersection(scope_repos):
        return []
    # Layers come from the process (config.active_client), never from `cwd`:
    # `cwd` is a tool-call argument and only drives repo auto-scoping above.
    dbs = query_dbs()
    # A commit during embedding or ranking can remove a hit or reuse its ID.
    # Retry once on a fresh snapshot, then withhold unstable results.
    for _ in range(2):
        before = [_db_stamp(db) for db in dbs]
        results = _search_layers(dbs, query, top, scope_types, scope_repos, rerank, word)
        if before == [_db_stamp(db) for db in dbs]:
            break
    else:
        return []
    if results and os.environ.get("RAG_QLOG", "off").lower() in ("on", "1", "true"):
        _log_query(query, scope_types, scope_repos, cwd, results[0]["reranked"], results)
    return results


def _search_layers(
    dbs: list[Path], query: str, top: int, scope_types: list[str] | None,
    scope_repos: list[str] | None, rerank: bool | None, word: re.Pattern | None = None,
) -> list[dict]:
    layers = [_load(db, scope_types, scope_repos) for db in dbs]
    if not any(layer[0] for layer in layers):
        return []

    # E5 model requires "query: " prefix for queries
    prefixed_query = f"query: {query}"
    qv = _get_model().encode(
        [prefixed_query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    ).astype(np.float32)[0]
    q_tokens = _tokenize(query)

    # BM25 is scored per index file (its own term statistics, so one layer's
    # vocabulary never shapes another's IDF), but cosine and BM25 are then
    # RANKED globally before fusion. Fusing per-layer rankings instead gave a
    # small layer's rank-1 the same score as the big layer's rank-1 and cost
    # -3.2pp hit@5 on the golden set. With a single DB this is exactly the
    # previous single-corpus ranking.
    meta: list[dict] = []
    emb_parts: list[np.ndarray] = []
    bm_parts: list[np.ndarray] = []
    for layer_meta, layer_embs, layer_bm25 in layers:
        if not layer_meta:
            continue
        meta.extend(layer_meta)
        emb_parts.append(layer_embs)
        bm_parts.append(layer_bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(layer_meta)))
    cos = np.concatenate(emb_parts) @ qv
    bm_scores = np.concatenate(bm_parts)
    if word is not None:
        # Filter only scoped rows, before fusion windows and optional reranking.
        keep = [i for i, row in enumerate(meta) if word.search(row["text"])]
        if not keep:
            return []
        meta = [meta[i] for i in keep]
        cos, bm_scores = cos[keep], bm_scores[keep]
    # Resolve exact ties with the other signal before truncating either list.
    # lexsort is stable, so complete ties retain the canonical layer order.
    hybrid = os.environ.get("RAG_HYBRID", "1").lower() in ("1", "on", "true")
    cos_order = np.lexsort((-bm_scores, -cos)) if hybrid else np.argsort(-cos, kind="stable")
    cos_scores_for_ranking = _fuse(query, meta, cos, cos_order, bm_scores, top, hybrid)

    rerank = _decide_rerank(rerank, scope_types, cos, cos_order)

    if rerank:
        candidate_k = min(len(meta), max(top * 4, 20))
        candidate_order = sorted(cos_scores_for_ranking.items(), key=lambda kv: -kv[1])[:candidate_k]
        pairs = [(query, meta[idx]["text"][:1500]) for idx, _ in candidate_order]
        try:
            ce_scores = _get_reranker().predict(pairs, show_progress_bar=False)
            reranked = sorted(
                zip(candidate_order, ce_scores), key=lambda x: -float(x[1])
            )[:top]
            fused = [(idx_score[0][0], float(idx_score[1])) for idx_score in reranked]
        except Exception as e:
            # Reranker unavailable (e.g. the code-rerank model isn't cached on this machine) ->
            # fall back to the fused ranking instead of failing the query. Keeps machines without
            # the 2.2GB model working at the floor. (ADR 0011)
            print(f"WARN: reranker unavailable, using fused ranking: {e}", file=sys.stderr)
            fused = sorted(cos_scores_for_ranking.items(), key=lambda kv: -kv[1])[:top]
    else:
        fused = sorted(cos_scores_for_ranking.items(), key=lambda kv: -kv[1])[:top]

    results: list[dict] = []
    for rank, (idx, score) in enumerate(fused, 1):
        m = meta[idx]
        results.append(
            {
                "rank": rank,
                "rrf": round(float(score), 4),
                "cos": round(float(cos[idx]), 3),
                "bm25": round(float(bm_scores[idx]), 2),
                "reranked": rerank,
                "source_type": m["source_type"],
                "repo": m["repo"],
                "language": m["language"],
                "symbol": m["symbol"],
                "path": m["path"],
                "start_line": m["start_line"],
                "end_line": m["end_line"],
                "text": m["text"],
            }
        )
    return results


def _fuse(
    query: str,
    meta: list[dict],
    cos: np.ndarray,
    cos_order: np.ndarray,
    bm_scores: np.ndarray,
    top: int,
    hybrid: bool,
) -> dict[int, float]:
    """Fuse cosine and BM25 rankings (RRF) plus symbol/recency priors."""
    if hybrid:
        bm_order = np.lexsort((-cos, -bm_scores))
        # Reciprocal Rank Fusion — take top (top*16, min 80) from each to bound work.
        fusion_window = min(len(meta), max(top * 16, 80))
        rrf: dict[int, float] = {}
        for rank, idx in enumerate(cos_order[:fusion_window]):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(bm_order[:fusion_window]):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + BM25_WEIGHT / (RRF_K + rank + 1)
        # A plain word in prose can also be the name of an unrelated function.
        q_idents = _symbol_lookups(query)
        if q_idents:
            for i, m in enumerate(meta):
                sym = (m.get("symbol") or "").lower()
                if sym and sym in q_idents:
                    rrf[int(i)] = rrf.get(int(i), 0.0) + 1.0 / (RRF_K + 1)
        # Recency prior — memory-scope chunks only (fresh memory wins ties). Deterministic:
        # reference = max mtime among memory candidates, linear decay over RECENCY_HALF_SECONDS.
        # Scaled by 1/(RRF_K+1) so the max boost equals one rank-step (gentle tie-break, not a
        # relevance override). Memory is never reranked downstream — this is the only freshness lever.
        if RAG_RECENCY_WEIGHT > 0:
            mem = [(i, m["mtime"]) for i, m in enumerate(meta)
                   if m.get("source_type") == "memory" and m.get("mtime")]
            if mem:
                ref = max(mt for _, mt in mem)
                for i, mt in mem:
                    decay = 1.0 - (ref - mt) / RECENCY_HALF_SECONDS
                    if decay > 0:
                        rrf[int(i)] = rrf.get(int(i), 0.0) + RAG_RECENCY_WEIGHT * decay / (RRF_K + 1)
        # Literal hits may fall outside both fusion windows. Rank them as
        # a group above nonmatches, retaining fused order inside each group.
        phrase, inline = _literal(query)
        if phrase:
            needle = ("`" if inline else "") + phrase
            pattern = _phrase_pattern(needle)
            tier = max(rrf.values(), default=0.0) + 1.0 / (RRF_K + 1)
            for i, m in enumerate(meta):
                if needle in m["text"] and pattern.search(m["text"]):
                    rrf[i] = rrf.get(i, 0.0) + tier
        cos_scores_for_ranking = rrf
    else:
        # Cosine-only: rank by cosine similarity
        cos_scores_for_ranking = {int(idx): float(cos[idx]) for idx in range(len(cos))}
    return cos_scores_for_ranking


def _decide_rerank(rerank: bool | None, scope_types: list[str] | None, cos: np.ndarray, cos_order: np.ndarray) -> bool:
    if rerank is not None:
        return rerank
    rerank = os.environ.get("RAG_RERANK", "off").lower() in ("on", "1", "true")
    # Rerank-eligible scopes = code (ADR-0011) + standards (2026-06-21 benchmark: rerank lifts
    # standards +14pp, hit@5 0.43->0.57). Gate on EVERY scoped type being rerank-friendly, so a
    # MIXED query that also includes memory never reranks: reranking memory regressed -10.5pp
    # (memory 0.921 -> 0.816 on the rerank=None path, ADR-0011). Hence search_knowledge
    # (memory+standards+plans+handoffs+adrs) stays un-reranked & protected, while a
    # standards-only or code-only rag_query reranks.
    is_rerank_scope = bool(scope_types) and all(
        any(rs in s for rs in ("code", "standards")) for s in scope_types
    )
    # Auto-trigger rerank on weak/ambiguous queries (if not explicitly disabled). In default
    # (ms-marco) mode, auto-rerank fires on any scope (net-positive there).
    auto_allowed = RERANK_AUTO and (not RAG_CODE_RERANK or is_rerank_scope)
    if not rerank and auto_allowed:
        top1 = float(cos[cos_order[0]]) if len(cos_order) > 0 else 0.0
        top2 = float(cos[cos_order[1]]) if len(cos_order) > 1 else 0.0
        if top1 < RERANK_AUTO_THRESHOLD or (top1 - top2) < RERANK_AUTO_MARGIN:
            rerank = True
    # Selective rerank (ADR 0011 + 2026-06-21 benchmark): the fused ranking is weakest for
    # code and standards; rerank them when scope is restricted to those (memory excluded).
    if not rerank and RAG_CODE_RERANK and is_rerank_scope:
        rerank = True
    return rerank


def _log_query(
    query: str,
    scope_types: list[str] | None,
    scope_repos: list[str] | None,
    cwd: str | None,
    rerank: bool,
    results: list[dict],
) -> None:
    try:
        conn = sqlite3.connect(QLOG, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL"); conn.execute("PRAGMA busy_timeout=10000")  # WAL+timeout hardening
        conn.execute(
            """CREATE TABLE IF NOT EXISTS queries (
                ts REAL NOT NULL,
                cwd TEXT, query TEXT, scope_types TEXT, scope_repos TEXT,
                rerank INTEGER, top_score REAL, top_path TEXT, n_results INTEGER,
                client TEXT
            )"""
        )
        # Pre-layers logs lack the column. The active client is recorded so a
        # client purge can drop its rows even when cwd was outside its roots.
        if "client" not in {r[1] for r in conn.execute("PRAGMA table_info(queries)")}:
            conn.execute("ALTER TABLE queries ADD COLUMN client TEXT")
        top_score = float(results[0]["cos"]) if results else 0.0
        top_path = results[0]["path"] if results else ""
        conn.execute(
            "INSERT INTO queries (ts, cwd, query, scope_types, scope_repos, rerank, top_score, top_path, n_results, client) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                __import__("time").time(),
                cwd or _safe_cwd(),
                query[:500],
                ",".join(scope_types or []),
                ",".join(scope_repos or []),
                1 if rerank else 0,
                top_score,
                top_path,
                len(results),
                active_client(),
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass
