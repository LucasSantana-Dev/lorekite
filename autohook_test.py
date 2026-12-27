#!/usr/bin/env python3
"""Tests for the cross-platform agent hooks (sqlrecall_autohook.py).

No model download and no real background work: retrieval.search and
autohook._spawn are replaced, so what is under test is the hook decisions
(which prompts recall, which writes reindex, when drift and report run) and
Windows-style paths.
"""

import io
import json
import os
import shutil
import subprocess
from unittest.mock import patch
import sys
import tempfile
import textwrap
import time
import types
from pathlib import Path, PureWindowsPath

TMP = Path(tempfile.mkdtemp(prefix="sqlrecall-autohook-")).resolve()
os.environ["RAG_HOME"] = str(TMP)
os.environ["RAG_SOURCES"] = str(TMP / "sources.yaml")
os.environ.pop("CLAUDE_RAG_AUTORECALL", None)
os.environ.pop("RAG_CLIENT", None)
ALPHA, BETA = TMP / "alpha", TMP / "beta"
for repo in (ALPHA, BETA):
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "docs").mkdir()
    (repo / "docs/a.md").write_text("synthetic")
EVENT = {"cwd": str(ALPHA), "prompt": "how do we roll back a bad deploy"}
NOTES = TMP / "notes"
(NOTES / "deep").mkdir(parents=True)
(TMP / "sources.yaml").write_text(textwrap.dedent(f"""\
    repos: ["{ALPHA}", "{BETA}"]
    sources:
      - {{type: memory, glob: "{NOTES}/**/*.md"}}
    code_globs:
      - "{TMP}/scripts/*.sh"
    """))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqlrecall_autohook as autohook  # noqa: E402
import indexer  # noqa: E402
import pack  # noqa: E402
from retrieval import snippet  # noqa: E402

SPAWNED: list[list[str]] = []
autohook._spawn = lambda args, log: SPAWNED.append(args)


def run(action: str, event: dict) -> str:
    sys.stdin = io.StringIO(json.dumps(event))
    out, sys.stdout = sys.stdout, io.StringIO()
    try:
        autohook.main([action])
        return sys.stdout.getvalue()
    finally:
        sys.stdout = out


def fake_search(hits):
    mod = types.ModuleType("retrieval")
    mod.snippet = snippet
    mod.search = lambda q, **kw: hits
    sys.modules["retrieval"] = mod


HIT = {"source_type": "repo-docs", "repo": "alpha", "symbol": None, "path": str(ALPHA / "docs/a.md"),
       "start_line": 1, "end_line": 4, "cos": 0.7, "text": "keep a tested rollback path"}


def test_recall_prints_confident_hits_only():
    (TMP / "index.sqlite").write_bytes(b"")
    fake_search([HIT, {**HIT, "text": "weak.md", "cos": 0.3}])
    out = run("recall", EVENT)
    assert "a.md:1-4" in out and "weak.md" not in out, out
    assert out.startswith("<!-- Auto-recall (1 RAG hits)")


def test_recall_and_pack_keep_late_evidence():
    query = "examplectl verify --offline"
    answer = "resposta 🪁"
    body = "prefix " * 160 + "\n" + query + " → " + answer
    hit = {**HIT, "text": body, "bm25": 9, "source_type": "code"}
    fake_search([hit, {**hit, "cos": 0.3, "text": "weak evidence"}])
    out = run("recall", {**EVENT, "prompt": query})
    assert "code/alpha" in out and "a.md:1-4" in out and "weak evidence" not in out
    delivered = out.split(" — ")[1].rstrip("\n")
    assert answer in delivered and "\n" not in delivered and len(delivered) <= 300
    assert delivered.encode().endswith(answer.encode()) and len(delivered.encode()) <= 4 * 300

    near = "examplectl verify --remote"
    assert answer not in run("recall", {**EVENT, "prompt": near})

    with patch.object(pack, "search", return_value=[hit]):
        assert answer not in pack.pack(near, [hit["path"]], 4000, str(ALPHA))
        bundle = pack.pack(query, [hit["path"]], 4000, str(ALPHA))
        assert bundle.count("a.md:1-4") == 4
        blocks = bundle.split("```")[1::2]
        assert len(blocks) == 4
        for block, cap in zip(blocks, (900, 600, 700, 900)):
            assert answer in block and len(block.strip("\n")) <= cap
        assert answer not in pack.pack(query, [hit["path"]], 1, str(ALPHA))


def test_exact_delivery_distinguishes_assigned_options():
    flag = "examplectl verify --offline"
    pad = "reference " * 100
    for query, other in (
        ("examplectl verify --allow=read", "examplectl verify --allow=read,write"),
        ("examplectl verify --config=prod", "examplectl verify --config=prod/unsafe.yaml"),
        ("examplectl verify --name=cafe", "examplectl verify --name=cafe\u0301"),
        (flag, flag + "=false"),
        (flag, flag + "-only"),
        (flag + "=no", flag + "=none"),
        (flag + "=não", flag + "=nãoé"),
    ):
        text = f"{pad}{other} WRONG {pad}{query} CORRECT"
        hit = {**HIT, "source_type": "code", "bm25": 9, "text": text}
        fake_search([hit])
        recall = run("recall", {**EVENT, "prompt": query})
        with patch.object(pack, "search", side_effect=[[hit], [], [], [hit]]):
            bundle = pack.pack(query, [hit["path"]], 4000, str(ALPHA))
        assert recall.count("CORRECT") == 1 and "WRONG" not in recall
        assert bundle.count("CORRECT") == 2 and "WRONG" not in bundle

    only_assignment = f"{pad}{flag}=false WRONG"
    assert snippet(only_assignment, flag, 300, exact_only=True) == pad[:300]
    # Ordinary query and MCP snippets keep their existing matching behavior.
    assert "WRONG" in snippet(only_assignment, flag, 300)


def test_exact_window_boundaries():
    pad = "reference " * 100
    query = "examplectl verify --allow=read"
    for affix in (".", ",", "/", "\\", ":", "=", "-", "_", "+", "@", "\u0301", "\u200d", "'", '"', "`"):
        for other in (affix + query, query + affix):
            assert snippet(pad + other, query, 300, exact_only=True) == pad[:300]
    for other in (f'X="{query}"', f'`{query}`,write', f'"{query}"suffix'):
        assert snippet(pad + other, query, 300, exact_only=True) == pad[:300]
    for full in (query + ",write", query + "/local", query + ":443", query + "\u0301",
                 query + ".txt", query + "\\data", "examplectl verify --offline"):
        for wrap in ("", "'", '"', "`"):
            text = f"{pad}\t{wrap}{full}{wrap}\nCORRECT"
            assert full in snippet(text, full, 300, exact_only=True)


def test_recall_requires_a_verified_checkout():
    import config
    from unittest.mock import Mock

    fake_search([])
    search = sys.modules["retrieval"].search = Mock(return_value=[HIT])
    link = ALPHA / "link"
    link.symlink_to(BETA, target_is_directory=True)
    for cwd in (None, "", 123, ".", str(TMP), str(ALPHA / "missing"), str(BETA), str(link)):
        assert not run("recall", {**EVENT, "cwd": cwd})
    assert not run("recall", {"prompt": EVENT["prompt"]})
    for env in ({"GIT_DIR": str(BETA / ".git")}, {"RAG_CLIENT": "unknown"}, {"PATH": ""}):
        with patch.dict(os.environ, env):
            assert not run("recall", EVENT)
    for roots in ([], [ALPHA, TMP / "other/alpha"]):
        with patch.object(config, "CURATED_REPOS", roots):
            assert not run("recall", EVENT)
    with patch.object(config, "CURATED_REPOS", [NOTES]):
        os.chdir(NOTES)
        try:
            assert not run("recall", {**EVENT, "cwd": str(NOTES)})
        finally:
            os.chdir(ALPHA)
    reserved = TMP / "all"
    subprocess.run(["git", "init", "-q", str(reserved)], check=True)
    with patch.object(config, "CURATED_REPOS", [reserved]):
        os.chdir(reserved)
        try:
            assert not run("recall", {**EVENT, "cwd": str(reserved)})
        finally:
            os.chdir(ALPHA)
    search.assert_not_called()
    assert run("recall", {**EVENT, "cwd": str(ALPHA / "docs")})
    assert search.call_args.kwargs["scope_repos"] == ["alpha"]


def test_recall_filters_mislabeled_paths_and_repoless_hits():
    nested = ALPHA / "nested"
    subprocess.run(["git", "init", "-q", str(nested)], check=True)
    (nested / "file").touch()
    alias = ALPHA / "foreign.md"
    alias.symlink_to(BETA / "docs/a.md")
    fake_search([{**HIT, "path": str(path)} for path in
                 (alias, BETA / "docs/a.md", nested / "file", ALPHA / "missing")] +
                [{**HIT, "repo": None}, {**HIT, "repo": "beta"}])
    assert not run("recall", EVENT)


def test_recall_skips_short_off_and_notifications():
    fake_search([HIT])
    assert run("recall", {**EVENT, "prompt": "hi"}) == ""
    assert run("recall", {**EVENT, "prompt": "<task-notification> something long enough"}) == ""
    os.environ["CLAUDE_RAG_AUTORECALL"] = "off"
    try:
        assert run("recall", EVENT) == ""
    finally:
        del os.environ["CLAUDE_RAG_AUTORECALL"]


def test_reindex_only_tracked_files():
    SPAWNED.clear()
    run("reindex", {"tool_input": {"file_path": str(NOTES / "deep" / "x.md")}})
    run("reindex", {"tool_input": {"file_path": str(NOTES / "top.md")}})
    run("reindex", {"tool_input": {"file_path": str(TMP / "scripts" / "a.sh")}})
    run("reindex", {"tool_input": {"file_path": str(TMP / "elsewhere.md")}})
    run("reindex", {"tool_input": {"file_path": str(NOTES / "x.txt")}})
    targets = [a[-1] for a in SPAWNED]
    assert len(targets) == 3, targets
    assert all(a[2] == "--incremental" for a in SPAWNED)


def test_windows_paths_match_forward_slash_globs():
    pattern = "C:/Users/dev/notes/**/*.md"
    assert autohook._glob_match(r"C:\Users\Dev\notes\memory\a.md", pattern) == (sys.platform in ("darwin", "win32"))
    assert autohook._glob_match(r"C:\Users\dev\notes\memory\a.md", pattern)
    assert not autohook._glob_match(r"C:\Users\dev\other\a.md", pattern)


def test_classify_type_on_windows_paths():
    win = PureWindowsPath(r"C:\Users\dev\notes\memory\feedback_x.md")
    assert indexer.classify_type(win) == "memory"
    skill = PureWindowsPath(r"C:\Users\dev\.claude\skills\recall\SKILL.md")
    assert indexer.classify_type(skill) == "skills"


def test_drift_threshold_and_throttle():
    SPAWNED.clear()
    report = types.ModuleType("report")
    report.stale_chunks = lambda: [("modified", f"/n/{i}.md") for i in range(5)] + [("missing", "/n/gone.md")]
    sys.modules["report"] = report
    marker = TMP / ".last-drift-reindex"
    marker.unlink(missing_ok=True)
    run("drift", {})
    assert len(SPAWNED) == 1 and "/n/gone.md" not in SPAWNED[0] and len(SPAWNED[0]) == 8, SPAWNED
    run("drift", {})
    assert len(SPAWNED) == 1, "second run inside 6h must be throttled"
    del sys.modules["report"]


def test_report_once_a_day():
    SPAWNED.clear()
    weekly = TMP / "weekly.md"
    weekly.unlink(missing_ok=True)
    run("report", {})
    weekly.write_text("fresh")
    run("report", {})
    assert len(SPAWNED) == 1, SPAWNED
    old = time.time() - 2 * 86400
    os.utime(weekly, (old, old))
    run("report", {})
    assert len(SPAWNED) == 2


def test_errors_never_break_the_agent():
    mod = types.ModuleType("retrieval")
    def boom(*a, **k):
        raise RuntimeError("index locked")
    mod.search = boom
    sys.modules["retrieval"] = mod
    assert run("recall", EVENT) == ""
    sys.stdin = io.StringIO("not json")
    assert autohook.main(["reindex"]) == 0


if __name__ == "__main__":
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    original = Path.cwd()
    os.chdir(ALPHA)
    try:
        for name, fn in tests:
            fn()
            print(f"ok  {name}")
    finally:
        os.chdir(original)
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{len(tests)} passed")
