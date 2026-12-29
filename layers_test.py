#!/usr/bin/env python3
"""Tests for client layers: routing into per-client index files and query isolation.

No model download: a bag-of-words fake stands in for the embedding model, so
ranking here is lexical. What is under test is WHICH index files a note lands
in and which files a query may read, not ranking quality.
"""

import hashlib
import io
import subprocess
from unittest.mock import patch
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp(prefix="sqlrecall-layers-")).resolve()
os.environ["RAG_HOME"] = str(TMP)
os.environ["RAG_SOURCES"] = str(TMP / "sources.yaml")
os.environ["RAG_SESSIONS_DIR"] = str(TMP / "sessions")
os.environ["RAG_RERANK_AUTO"] = "off"  # no cross-encoder download; routing is under test
os.environ.pop("RAG_CLIENT", None)

NOTES, ACME, BETA = TMP / "notes", TMP / "acme", TMP / "beta"
REAL, LINK = TMP / "real", TMP / "link"  # a notes dir reached through a symlink
for d in (NOTES, ACME, BETA, REAL, TMP / "sessions" / "p"):
    d.mkdir(parents=True)
LINK.symlink_to(REAL)
(TMP / "sources.yaml").write_text(textwrap.dedent(f"""\
    repos: ["{ACME}/alpha", "{ACME}/beta"]
    sources:
      - {{type: memory, glob: "{NOTES}/**/*.md"}}
      - {{type: memory, glob: "{ACME}/**/*.md"}}
      - {{type: memory, glob: "{BETA}/**/*.md"}}
      - {{type: memory, glob: "{LINK}/**/*.md"}}
    clients:
      acme:
        roots: ["{ACME}"]
      beta:
        roots: ["{BETA}"]
    """))


def note(path: Path, body: str, client: str | None = None) -> Path:
    fm = f"---\nname: {path.stem}\nclient: {client}\n---\n" if client else ""
    path.write_text(f"{fm}# {path.stem}\n\n{body}\n")
    return path


GENERAL = note(NOTES / "general.md", "rollback lesson: always keep a tested rollback path")
TAGGED_BETA = note(NOTES / "tagged-beta.md", "beta pricing zebra tiers are confidential", client="beta")
GHOST = note(NOTES / "ghost.md", "ghost client typo note octopus", client="ghost")
ACME_RULE = note(ACME / "acme-rule.md", "acme billing walrus rule charges on the fifth")
ACME_LESSON = note(ACME / "lesson.md", "retry lesson: make handlers idempotent", client="none")
LINKED = note(REAL / "linked.md", "linked lesson reached through a symlinked glob")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import indexer  # noqa: E402
import retrieval  # noqa: E402
import session_chunker  # noqa: E402


class FakeModel:
    def encode(self, texts, **_kw):
        out = np.zeros((len(texts), config.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in retrieval._tokenize(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16) % config.DIM
                out[i, h] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


MODEL = FakeModel()
retrieval._model = MODEL
CONNS: dict[Path, sqlite3.Connection] = {}


def conn_for(db: Path) -> sqlite3.Connection:
    if db not in CONNS:
        CONNS[db] = indexer.connect(db)
    return CONNS[db]


def paths_in(db: Path) -> set[str]:
    if not db.exists():
        return set()
    return {Path(r[0]).name for r in sqlite3.connect(db).execute("SELECT DISTINCT path FROM chunks")}


def found(query: str, cwd: str | None = None) -> set[str]:
    retrieval._cache.clear()
    return {Path(r["path"]).name for r in retrieval.search(query, top=10, scope_repos=["all"], cwd=cwd)}


GEN_DB, ACME_DB, BETA_DB = config.DB, config.client_db("acme"), config.client_db("beta")
indexer.index_files(conn_for, MODEL, indexer.iter_md_sources(), [])


def test_wal_cache():
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    path = note(NOTES / "live.md", "oldmarker receipt policy for archiving all synthetic receipts every Friday")

    def update():
        files = [("memory", path)] if path.exists() else []
        indexer.index_files(conn_for, MODEL, files, [str(path)])

    def hits():
        rows = retrieval.search("marker", top=20, scope_repos=["all"], rerank=False)
        return "".join(r["text"] for r in rows if r["path"] == str(path))

    update()
    with closing(sqlite3.connect(GEN_DB)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM chunks").fetchone()
        before = GEN_DB.stat()
        assert "oldmarker" in hits()
        other = retrieval._load(BETA_DB, None, None)
        note(path, "newmarker receipt policy for archiving all synthetic receipts every Monday")
        update()
        with ThreadPoolExecutor(4) as pool:
            for text in pool.map(lambda _: hits(), range(8)):
                assert "newmarker" in text and "oldmarker" not in text
        assert retrieval._load(BETA_DB, None, None) is other
        # A deletion can commit after loading but before ranking finishes.
        encode = MODEL.encode

        def delete_once(*args, **kwargs):
            if path.exists():
                path.unlink()
                update()
            return encode(*args, **kwargs)

        with patch.object(MODEL, "encode", delete_once):
            assert not hits()
        assert not hits()
        after = GEN_DB.stat()
        assert (before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size)


def test_wal_visible_before_commit():
    path = note(NOTES / "commit.md", "oldmarker receipt policy for archiving all synthetic receipts every Friday")
    indexer.index_files(conn_for, MODEL, [("memory", path)], [str(path)])
    writer = conn_for(GEN_DB)
    wal = Path(f"{GEN_DB}-wal")
    stat = Path.stat

    def hits():
        return "".join(r["text"] for r in retrieval.search("marker", top=20, scope_repos=["all"], rerank=False)
                       if r["path"] == str(path))

    assert "oldmarker" in hits()
    for sql, old, new in (("UPDATE chunks SET text='newmarker'", "oldmarker", "newmarker"),
                          ("DELETE FROM chunks", "newmarker", "")):
        writer.execute(sql + " WHERE path=?", (str(path),))
        # Simulate the WAL frames already on disk before SQLite publishes
        # the commit. The observed WAL attributes stay identical across it.
        visible = list(wal.stat())
        visible[6] += 4096  # simulate the new file size during the pre-commit window
        future = os.stat_result(visible)
        with patch.object(Path, "stat", lambda p, **kw: future if p == wal else stat(p, **kw)):
            retrieval._cache.clear()  # force a snapshot in the pre-commit window
            assert old in hits()
            writer.commit()
            for _ in range(10):
                assert hits() == new
    with patch.object(retrieval, "_load_uncached", wraps=retrieval._load_uncached) as load:
        for _ in range(50):
            assert not hits()
        load.assert_not_called()
    # No observer may pin WAL frames or reuse a generation on reconnect.
    stamp = retrieval._db_stamp(GEN_DB)
    assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)
    retrieval._close_observers()
    assert retrieval._db_stamp(GEN_DB)[0] is not stamp[0]


def test_replace_cache():
    from contextlib import closing

    db = TMP / "swap.sqlite"
    replacement = TMP / "replacement.sqlite"
    for target, text in ((db, "oldmarker"), (replacement, "newmarker")):
        with closing(indexer.connect(target)) as conn:
            conn.execute("""INSERT INTO chunks
                (source_type, path, start_line, end_line, text, file_sha, mtime, embedding)
                VALUES ('memory', 'demo', 1, 1, ?, 'fixture', 1, ?)""", (text, MODEL.encode([text]).tobytes()))
            conn.commit()
    old = retrieval._load(db, None, None)
    assert retrieval._load(db, None, None) is old
    stamp = db.stat()
    assert stamp.st_size == replacement.stat().st_size
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(db)
    assert retrieval._load(db, None, None)[0][0]["text"] == "newmarker"
    # A broken replacement must not fall back to the previous cached rows.
    db.write_bytes(b"invalid sqlite database")
    try:
        retrieval._load(db, None, None)
    except sqlite3.DatabaseError:
        pass
    else:
        raise AssertionError("expected a read error, not cached data")
    db.unlink()
    assert not retrieval._load(db, None, None)[0] and not db.exists()


def test_routing():
    assert paths_in(GEN_DB) == {"general.md", "lesson.md", "linked.md"}, paths_in(GEN_DB)
    assert paths_in(ACME_DB) == {"acme-rule.md"}, paths_in(ACME_DB)
    assert paths_in(BETA_DB) == {"tagged-beta.md"}, paths_in(BETA_DB)


def test_unknown_client_is_skipped_not_general():
    everywhere = paths_in(GEN_DB) | paths_in(ACME_DB) | paths_in(BETA_DB)
    assert "ghost.md" not in everywhere


def test_no_active_client_reads_general_only():
    os.chdir(TMP)
    assert config.active_client() is None
    assert "acme-rule.md" not in found("acme billing walrus rule")
    assert "tagged-beta.md" not in found("beta pricing zebra tiers")
    assert "general.md" in found("rollback lesson")


def test_active_client_sees_own_layer_never_other():
    os.chdir(ACME)
    assert config.active_client() == "acme"
    assert "acme-rule.md" in found("acme billing walrus rule")
    assert "tagged-beta.md" not in found("beta pricing zebra tiers")
    assert "lesson.md" in found("retry idempotent handlers")  # client: none lesson stays reachable
    os.chdir(TMP)


def test_tool_cwd_argument_cannot_switch_client():
    os.chdir(TMP)
    assert "tagged-beta.md" not in found("beta pricing zebra tiers", cwd=str(BETA))


def test_env_override_and_fail_closed():
    os.chdir(ACME)
    os.environ["RAG_CLIENT"] = "beta"
    try:
        hits = found("beta pricing zebra tiers acme billing walrus")
        assert "tagged-beta.md" in hits and "acme-rule.md" not in hits, hits
        os.environ["RAG_CLIENT"] = "none"
        assert "acme-rule.md" not in found("acme billing walrus rule")
        os.environ["RAG_CLIENT"] = "ghost"
        try:
            found("anything")
            raise AssertionError("unknown RAG_CLIENT must raise, not fall back")
        except ValueError:
            pass
    finally:
        os.environ.pop("RAG_CLIENT", None)
        os.chdir(TMP)


def test_note_changing_layer_leaves_old_index():
    note(GENERAL, "rollback lesson moved under acme", client="acme")
    indexer.index_files(conn_for, MODEL, [("memory", GENERAL)], [str(GENERAL)])
    assert "general.md" not in paths_in(GEN_DB)
    assert "general.md" in paths_in(ACME_DB)


def test_sessions_route_by_recorded_cwd():
    s = TMP / "sessions" / "p"
    (s / "in-acme.jsonl").write_text(
        json.dumps({"cwd": str(ACME), "type": "user", "message": {"role": "user", "content": "x" * 200}}) + "\n")
    (s / "no-cwd.jsonl").write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "y" * 200}}) + "\n")
    chunks = list(session_chunker.iter_session_chunks(days=1))
    by_file = {Path(c["path"]).name: c["db"] for c in chunks}
    assert "no-cwd.jsonl" not in by_file, by_file  # clients configured: unroutable -> skipped
    assert by_file.get("in-acme.jsonl") == ACME_DB, by_file


def test_frontmatter_variants_fail_closed():
    out = NOTES / "x.md"  # outside every client root: path routing would say general
    beta = config.client_db("beta")
    cases = {
        "\ufeff---\nclient: beta\n---\nbody": beta,               # BOM
        "---\nclient: beta  # primary\n---\nbody": beta,           # YAML comment
        "---\nmetadata:\n  client: beta\n---\nbody": beta,        # nested under metadata
        "---\r\nclient: beta\r\n---\r\nbody": beta,             # CRLF
        "---\nclient: [beta]\n---\nbody": None,                  # list: skip, not general
        "---\nclient:\n---\nbody": None,                         # empty: skip
        "---\nclient: beta: x: [\n---\nbody": None,              # unparseable YAML: skip
        "---\nclient: Beta\n---\nbody": None,                    # slugs are lowercase: skip
        '---\n"client": beta\n---\nbody': beta,                  # quoted key
        "---\n{client: beta}\n---\nbody": beta,                  # flow mapping
        "---\nproject:\n  client: beta\n---\nbody": None,       # client line nested elsewhere: skip
        "---\nname: x\n---\nclient: beta in the body": config.DB,  # body text is not frontmatter
    }
    for text, want in cases.items():
        got = indexer.route(out, text)
        assert got == want, (text, got, want)


def test_roots_and_db_validation():
    for bad in ({"x": {"roots": str(NOTES)}}, {"x": {"roots": ["/"]}}, {"x": {"roots": [str(Path.home())]}},
                {"x": {"roots": [str(Path.home().parent)]}}, {"x": {"roots": [str(TMP)]}},  # contains $HOME / RAG_HOME
                {"x": {"db": str(config.DB)}}, {"x": {"db": str(TMP / "d.sqlite")}, "y": {"db": str(TMP / "d.sqlite")}},
                *([{"x": {"db": str(config.DB).upper()}}] if sys.platform in ("darwin", "win32") else [])):
        try:
            config._load_clients(bad)
            raise AssertionError(f"must reject {bad}")
        except SystemExit:
            pass


def test_case_insensitive_roots():
    if sys.platform not in ("darwin", "win32"):
        return
    assert config.client_for_path(str(ACME).upper() + "/a.md") == "acme"


def test_symlinked_glob_layer_move():
    note(LINKED, "linked lesson now belongs to acme", client="acme")
    # main --incremental purges by resolved path; storage must use the same key.
    indexer.index_files(conn_for, MODEL, [("memory", LINKED.resolve())], [str(LINKED.resolve())])
    assert "linked.md" not in paths_in(GEN_DB), paths_in(GEN_DB)
    assert "linked.md" in paths_in(ACME_DB)


def test_orphan_client_index_detected():
    orphan = TMP / "index.client-gone.sqlite"
    backup = TMP / "index.client-acme.backup-1.sqlite"
    custom = TMP / "elsewhere" / "old-client.sqlite"  # custom db: only the registry knows it
    custom.parent.mkdir()
    for f in (orphan, backup, custom):
        f.touch()
    indexer.REGISTRY.write_text(json.dumps({"old": {"db": str(custom), "roots": []}}))
    try:
        assert indexer.orphan_client_indexes() == sorted([orphan, custom]), indexer.orphan_client_indexes()
        try:
            indexer.check_orphans()
            raise AssertionError("orphans must stop the build")
        except SystemExit:
            pass
    finally:
        for f in (orphan, backup, custom, indexer.REGISTRY):
            f.unlink()


def test_markdown_globs_with_directory_prefixes():
    # A directory component such as proj-* must retain its literal prefix.
    # Nested **, exact paths, deduplication, and quarantine rules still apply.
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        root = Path(tmp)
        paths = [root / name for name in (
            "proj-alpha/memory/alpha.md", "proj-beta/memory/beta.md",
            "proj-alpha/memory/nested/deep.md", "other/memory/ignored.md",
            "proj-beta/memory/quarantine/untrusted.md",
        )]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# fixture\n")
        original = indexer.SOURCES
        try:
            indexer.SOURCES = [("memory", str(root / "proj-*/memory/*.md"))]
            assert {p for _, p in indexer.iter_md_sources()} == set(paths[:2])
            indexer.SOURCES += [
                ("memory", str(root / "proj-*/**/*.md")),
                ("memory", str(paths[0])),
            ]
            matched = [p for _, p in indexer.iter_md_sources()]
            assert set(matched) == set(paths[:3])
            assert len(matched) == 3  # overlapping globs and exact path
        finally:
            indexer.SOURCES = original


def test_slug_cannot_escape_root():
    try:
        config._load_clients({"../evil": {}})
        raise AssertionError("path-like slug must be rejected")
    except SystemExit:
        pass


def test_repo_scope_adapters():
    import mcp_server
    import query
    import sqlrecall_autohook as hook

    alpha, beta = config.CURATED_REPOS
    prompt = "strawberry deployment credential rotation procedure"
    files = []
    for repo, body in [(alpha, "coconut invoice tax accounting payment refunds ledger"), (beta, (prompt + " ") * 4)]:
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        (repo / "docs").mkdir()
        files.append(("repo-docs", note(repo / "docs/keys.md", body)))
    indexer.index_files(conn_for, MODEL, files, [])
    os.chdir(alpha)
    try:
        def cli(scope):
            flags = ["--scope-repo", scope] if scope else []
            with patch.object(sys, "argv", ["query", prompt, "--fast", "--top", "20", *flags]), \
                    patch.object(sys, "stdout", io.StringIO()) as out:
                assert query.main() == 0
                return out.getvalue()

        def mcp(scope):
            args = {"query": prompt, "rerank": False, "top": 20, "cwd": str(alpha)}
            if scope:
                args["scope_repos"] = [scope]
            call = {"id": 1, "method": "tools/call", "params": {"name": "rag_query", "arguments": args}}
            with patch.object(mcp_server, "_prewarm", lambda: None), \
                    patch.object(sys, "stdin", io.StringIO(json.dumps(call))), \
                    patch.object(sys, "stdout", io.StringIO()) as out:
                mcp_server.main()
                return json.loads(out.getvalue())["result"]["content"][0]["text"]

        # Same client, two repos: automatic injection stays local even though
        # explicit queries may deliberately span both.
        out = hook.recall({"cwd": str(alpha), "prompt": prompt})
        assert "beta" not in out and "strawberry" not in out, out
        for adapter in (cli, mcp):
            for scope in (None, "alpha", "beta", "all"):
                text = adapter(scope)
                assert ("alpha/docs/keys.md" in text) == (scope != "beta"), (adapter, scope)
                assert ("beta/docs/keys.md" in text) == (scope in ("beta", "all")), (adapter, scope)
                assert "tagged-beta.md" not in text and "zebra" not in text
        os.chdir(beta)
        event = {"cwd": str(beta), "prompt": prompt}
        assert "beta/docs/keys.md" in hook.recall(event)
        for client in ("none", "beta"):
            with patch.dict(os.environ, RAG_CLIENT=client):
                assert not hook.recall(event)
    finally:
        os.chdir(TMP)


def test_nested_worktree_scope():
    import sqlrecall_autohook as hook

    outer, separate = ACME / "parent", ACME / "separate"
    nested, unknown = outer / "nested", outer / "unlisted"
    subprocess.run(["git", "init", "-q", str(outer)], check=True)
    git = ["git", "-C", str(outer), "-c", "user.name=Demo", "-c", "user.email=demo@example.invalid"]
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "fixture"], check=True)
    for repo in (nested, separate, unknown):
        subprocess.run([*git, "worktree", "add", "-q", "--detach", str(repo)], check=True)
        assert (repo / ".git").is_file()
    prompt = "pistachio recovery rotation runtime procedure"
    docs = []
    for repo in (outer, nested, separate, unknown):
        (repo / "docs").mkdir()
        docs.append(note(repo / "docs/guide.md", (prompt + " ") * 4))
    link = TMP / "linked"
    link.symlink_to(outer, target_is_directory=True)
    alias = link / nested.name
    files = [("repo-docs", path) for path in docs]
    purge = list(map(str, docs))
    roots = config.CURATED_REPOS
    saved = roots[:]
    os.chdir(nested / "docs")
    try:
        for order in ([outer, nested, separate], [separate, nested, outer], [outer, alias, separate]):
            roots[:] = order
            assert indexer.classify_repo(docs[1]) == "nested"
            assert retrieval.cwd_repo() == "nested"
            assert retrieval.cwd_repo(str(alias / "docs")) == "nested"
            assert retrieval.cwd_repo(str(separate)) == "separate"
            indexer.index_files(conn_for, MODEL, files, purge)
            hits = retrieval.search(prompt, rerank=False)
            assert [r["path"] for r in hits] == [str(docs[1])]
            event = {"prompt": prompt, "cwd": str(alias / "docs")}
            assert "nested/docs/guide.md" in hook.recall(event)
            assert not hook.recall(dict(event, cwd=str(separate)))
            with patch.dict(os.environ, RAG_CLIENT="beta"):
                assert not hook.recall(event)
                assert not retrieval.search(prompt, rerank=False)
            assert not retrieval.search(prompt, cwd=str(unknown), rerank=False)
            assert not indexer.classify_repo(docs[3])

        roots[:] = [outer, nested]
        code = nested / "retry.py"
        suite = nested / "retry.bats"
        code.write_text("def pistachio_rotation_procedure():\n    return True\n")
        suite.write_text('@test "pistachio" { true; }\n')
        paths = [str(code), str(suite)]
        db = conn_for(ACME_DB)

        def indexed():
            return db.execute("SELECT repo, path FROM chunks WHERE path IN (?, ?) ORDER BY path", paths).fetchall()

        indexer.index_files(conn_for, MODEL, indexer.iter_code_sources(), paths)
        assert indexed() == [("nested", p) for p in sorted(paths)], indexed()
        graph = nested / "graphify-out"
        graph.mkdir()
        (graph / "graph.json").write_text("{}")
        indexer.index_files(conn_for, MODEL, [("code", code), ("code", suite)], paths)
        assert not indexed()  # the parent's graph policy cannot override the child's

        second = ACME / "copy" / "nested"
        second.mkdir(parents=True)
        other_name = ACME / "renamed"
        other_name.symlink_to(nested, target_is_directory=True)
        for conflict in (second, other_name, alias):
            roots[:] = [outer, nested, conflict]
            assert not indexer.classify_repo(docs[1])
            assert not retrieval.search(prompt, rerank=False)
            assert not retrieval.search(prompt, scope_repos=["nested"], rerank=False)
            with patch.object(retrieval, "search") as search:
                assert not hook.recall(event)
                search.assert_not_called()
        roots[:] = [outer]
        assert not retrieval.search(prompt, rerank=False)
        assert not hook.recall(event)
        roots[:] = [outer, nested]
        conn_for(ACME_DB).execute("UPDATE chunks SET repo='parent' WHERE path=?", (str(docs[1]),))
        conn_for(ACME_DB).commit()
        assert not retrieval.search(prompt, rerank=False)
        indexer.index_files(conn_for, MODEL, [("repo-docs", alias / "docs/guide.md")], [str(docs[1])])
        assert [r["repo"] for r in retrieval.search(prompt, rerank=False)] == ["nested"]
    finally:
        roots[:] = saved
        os.chdir(TMP)


def test_rerank_adapters():
    import mcp_server
    import query

    indexer.index_files(conn_for, MODEL, [
        (kind, note(NOTES / f"policy-{kind}.md", "synthetic ranking fixture"))
        for kind in ("code", "standards", "memory")
    ], [])
    retrieval._cache.clear()

    def cli(scope, *flags):
        argv = ["query", "unmatched", "--scope", scope, "--top", "20", *flags]
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", io.StringIO()) as out:
            assert query.main() == 0 and "policy-" in out.getvalue(), out.getvalue()

    def mcp(scope, **options):
        args = {"query": "unmatched", "scope_types": scope, "top": 20, **options}
        call = {"id": 1, "method": "tools/call", "params": {"name": "rag_query", "arguments": args}}
        with patch.object(mcp_server, "_prewarm", lambda: None), \
                patch.object(sys, "stdin", io.StringIO(json.dumps(call))), \
                patch.object(sys, "stdout", io.StringIO()) as out:
            mcp_server.main()
            assert "policy-" in json.loads(out.getvalue())["result"]["content"][0]["text"]

    with patch.dict(os.environ, RAG_RERANK="off", RAG_CODE_RERANK="off"), \
            patch.object(retrieval, "RAG_CODE_RERANK", False), \
            patch.object(retrieval, "RERANK_AUTO", True), \
            patch.object(retrieval, "_get_reranker") as load:
        load.return_value.predict.side_effect = lambda pairs, **kw: [1.0] * len(pairs)
        mcp_server._prewarm()
        for _ in range(2):
            mcp(["code"])
        load.assert_not_called()
        mcp(["code"], rerank=True)  # undeclared MCP field cannot enable a model
        cli("code")
        load.assert_not_called()
        cli("code", "--rerank", "on")
        load.assert_called_once()
        load.reset_mock()
        with patch.object(retrieval, "RAG_CODE_RERANK", True):
            mcp(["code"])
            cli("standards")
            assert load.call_count == 2
            load.reset_mock()
            mcp(["code"], rerank=False)
            cli("code", "--fast")
            cli("code", "--rerank", "off")
            for scope in ([], ["memory"], ["memory", "code"]):
                mcp(scope)
                cli(",".join(scope), "--rerank", "on")
            load.assert_not_called()
        del os.environ["RAG_RERANK"]
        mcp(["code"])  # weak match, automatic policy enabled
        cli("code")
        assert load.call_count == 2
        load.reset_mock()
        with patch.dict(os.environ, RAG_RERANK="on"):
            mcp(["memory"])
            cli("memory")
            load.assert_not_called()
            mcp(["standards"])
            load.assert_called_once()


def test_bats_discovery_and_incremental():
    alpha, beta = config.CURATED_REPOS
    suite = alpha / "commands.bats"
    suite.write_text("""#!/usr/bin/env bats
setup() {
  export SAMPLE="a helper that must stay searchable"
}
@test "sunstone restores saved preferences" {
  run echo '}'
  [ "$status" -eq 0 ]
}
@test 'pear' {
  true
}
""")
    excluded = alpha / "vendor" / "ignored.bats"
    excluded.parent.mkdir()
    excluded.write_bytes(suite.read_bytes())
    huge = alpha / "large.bats"
    huge.write_bytes(b"x" * (indexer.MAX_FILE_BYTES + 1))
    quarantined = alpha / "quarantine" / "ignored.bats"
    quarantined.parent.mkdir()
    quarantined.write_bytes(suite.read_bytes())
    binary = alpha / "binary.bats"
    binary.write_bytes(b"\x00" + suite.read_bytes())
    other = beta / "other.bats"
    other.write_bytes(suite.read_bytes())

    files = indexer.iter_code_sources()
    assert ("code", suite) in files and ("code", other) in files
    assert ("code", huge) not in files and ("code", excluded) not in files
    indexer.index_files(conn_for, MODEL, files, [])

    def hits():
        with patch.dict(os.environ, RAG_CLIENT="acme"):
            return retrieval.search("sunstone", top=20, scope_types=["code"], scope_repos=["alpha"], rerank=False)

    result = hits()
    assert {r["path"] for r in result} == {str(suite)}, result
    assert {r["symbol"] for r in result} == {"setup", "sunstone restores saved preferences", "pear"}
    first = result[0]
    assert (first["language"], first["start_line"], first["end_line"]) == ("shell", 5, 8)
    assert "sunstone" in first["text"] and "pear" not in first["text"]
    assert suite.name not in paths_in(GEN_DB)
    assert indexer.classify_type(suite) == "code"
    suite.write_text('@test "moonstone" { true; }\n')
    changed = [suite, huge, excluded, binary, quarantined]
    indexer.index_files(conn_for, MODEL, [(indexer.classify_type(p), p) for p in changed], [str(suite)])
    assert [r["symbol"] for r in hits()] == ["moonstone"]
    suite.unlink()
    indexer.index_files(conn_for, MODEL, [], [str(suite)])
    assert not hits()


def test_bats_canonical_paths():
    # A symlinked parent models /tmp -> /private/tmp on macOS.
    from types import SimpleNamespace

    repo = LINK / "alpha"
    repo.mkdir()
    suite = repo / "unit.bats"
    bad = [repo / "vendor/memory/secret.bats", TMP / "outside/plans/secret.bats"]
    for path in [suite, *bad]:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('@test "before" { true; }\n')
    target = suite.resolve()
    assert suite.samefile(target) and target != suite
    read = Path.read_text

    def guarded(path, *args, **kwargs):
        if path.suffix == ".bats":
            assert path.resolve() == target, path
        return read(path, *args, **kwargs)

    def build(*paths):
        args = ["indexer", "--incremental", *map(str, paths)] if paths else ["indexer"]
        with patch.object(sys, "argv", args), patch.object(Path, "read_text", guarded):
            assert indexer.main() == 0
        return conn_for(GEN_DB).execute(
            "SELECT source_type, repo, path, symbol FROM chunks WHERE path LIKE '%.bats'"
        ).fetchall()

    globs = [("memory", str(bad[0])), ("plans", str(bad[1])), ("memory", str(suite))]
    with patch.object(indexer, "CURATED_REPOS", [repo]), patch.object(indexer, "SOURCES", globs), \
            patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=lambda _: MODEL)}):
        assert build() == [("code", "alpha", str(target), "before")]
        replacement = repo / "replacement"
        replacement.write_text('@test "after" { true; }\n')
        replacement.replace(suite)
        expected = [("code", "alpha", str(target), "after")]
        assert build(target, suite, *bad) == expected
        link = repo / "alias.bats"
        link.symlink_to(target)
        assert build(link) == expected  # never purge the target of a file symlink
        link.unlink()
        link.symlink_to(bad[1])
        assert build(link) == expected
        suite.unlink()
        assert not build(suite)


def test_shell_regions():
    from chunkers import chunk_file, chunk_fallback, MAX_CHUNK_LINES

    helper = "launch() {\n  echo 'a sufficiently descriptive helper function'\n}"
    source = "\n".join(["# Configuration for a portable observatory", "export DOME=closed", helper,
                        "echo 'calibrate the telescope before the next step'", helper.replace("launch", "land"),
                        "echo 'finalize the nightly observation schedule'"])
    for ext in (".sh", ".bash", ".zsh"):
        file = Path("observatory" + ext)
        chunks = chunk_file(file, source)
        assert [(a, b, s) for a, b, _, s in chunks] == [
            (1, 2, ""), (3, 5, "launch"), (6, 6, ""), (7, 9, "land"), (10, 10, "")]
        assert "\n".join(c[2] for c in chunks) == source
        assert chunk_file(file, helper) == [(1, 3, helper, "launch")]
        short = "\n".join(["ZONE=west", helper, "set -eu", helper.replace("launch", "land"), "exit 0"])
        assert [(a, b, t) for a, b, t, s in chunk_file(file, short) if not s] == [
            (1, 1, "ZONE=west"), (5, 5, "set -eu"), (9, 9, "exit 0")]
        padding = "#!/bin/sh\n" + helper + "\n  \n# ----\n" + helper + "\n \t"
        assert [s for _, _, _, s in chunk_file(file, padding)] == ["launch", "launch"]
        plain = "# plain script\n" + "echo hello\n" * 10
        assert chunk_file(file, plain) == chunk_fallback(plain)
        long = ("# é" * 40 + "\n") * 50 + "echo x\n" * 300 + helper
        blocks = chunk_file(file, long)
        assert all(len(t) <= 4000 and b - a < MAX_CHUNK_LINES for a, b, t, _ in blocks)
        assert "\n".join(c[2] for c in blocks) == long

    alpha, beta = config.CURATED_REPOS
    script = alpha / "observatory.sh"
    excluded = alpha / "vendor" / "hidden.sh"
    excluded.parent.mkdir(exist_ok=True)
    for path in (script, excluded):
        path.write_text(source)
    files = indexer.iter_code_sources()
    assert ("code", script) in files and ("code", excluded) not in files
    indexer.index_files(conn_for, MODEL, [("code", script)], [])
    def search(repo):
        with patch.dict(os.environ, RAG_CLIENT="acme"):
            return retrieval.search("DOME", top=20, scope_types=["code"], scope_repos=[repo.name], rerank=False)
    assert any("DOME" in h["text"] for h in search(alpha))
    assert not any("DOME" in h["text"] for h in search(beta))
    script.write_text(helper)
    indexer.index_files(conn_for, MODEL, [("code", script)], [str(script)])
    assert not any("DOME" in h["text"] for h in search(alpha))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    order = ["test_routing", "test_unknown_client_is_skipped_not_general", "test_no_active_client_reads_general_only",
             "test_active_client_sees_own_layer_never_other", "test_tool_cwd_argument_cannot_switch_client",
             "test_env_override_and_fail_closed", "test_note_changing_layer_leaves_old_index",
             "test_sessions_route_by_recorded_cwd", "test_slug_cannot_escape_root",
             "test_frontmatter_variants_fail_closed", "test_roots_and_db_validation",
             "test_case_insensitive_roots", "test_symlinked_glob_layer_move", "test_orphan_client_index_detected",
             "test_markdown_globs_with_directory_prefixes", "test_repo_scope_adapters", "test_rerank_adapters",
             "test_wal_cache", "test_wal_visible_before_commit", "test_replace_cache", "test_bats_discovery_and_incremental",
             "test_bats_canonical_paths", "test_nested_worktree_scope", "test_shell_regions"]
    try:
        for name in order:
            globals()[name]()
            print(f"ok  {name}")
    finally:
        os.chdir(Path(__file__).resolve().parent)
        retrieval._close_observers()
        for c in CONNS.values():
            c.close()
        shutil.rmtree(TMP, ignore_errors=True)
    assert len(order) == len(tests), "update the ordered list"
    print(f"\n{len(order)} passed")
