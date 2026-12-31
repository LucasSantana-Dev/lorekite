#!/usr/bin/env python3
"""Simulate a blocked Windows model DLL without loading torch or changing policy."""

import json
import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

STUB = """\
import os

def blocked():
    if os.environ["TEST_MODEL_WINERROR"] == "429":
        from types import SimpleNamespace
        error = RuntimeError("private-url")
        error.response = SimpleNamespace(status_code=429)
        if os.environ["TEST_MODEL_STAGE"] == "import":
            raise error
        raise OSError("wrapped download failure") from error
    error = OSError("synthetic c10.dll loader failure")
    error.winerror = int(os.environ["TEST_MODEL_WINERROR"])
    raise error

if os.environ.get("TEST_MODEL_STAGE") == "import":
    blocked()

class SentenceTransformer:
    def __init__(self, *args, **kwargs):
        blocked()

models = object()
"""


def exercise(stage: str, winerror: int) -> tuple:
    with tempfile.TemporaryDirectory(prefix="sqlrecall-policy-") as tmp:
        home = Path(tmp)
        sources = home / "sources.yaml"
        sources.write_text("sources: []\n", encoding="utf-8")
        (home / "sentence_transformers.py").write_text(STUB, encoding="utf-8")
        db = home / "index.sqlite"
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE chunks (id, source_type, repo, language, symbol, "
                         "path, start_line, end_line, text, embedding, mtime)")
            conn.execute("INSERT INTO chunks VALUES (1, 'memory', '', '', '', "
                         "'fixture.md', 1, 1, 'fixture note', ?, 0)", (struct.pack("f", 1),))
        before = db.read_bytes()
        # Preserve only Python/OS launch essentials, never inherit a real RAG index.
        env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
               if key in os.environ}
        env.update(HOME=tmp, USERPROFILE=tmp, RAG_HOME=tmp, RAG_DB=str(db),
                   RAG_SOURCES=str(sources), RAG_DIM="1", PYTHONPATH=tmp,
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TEST_MODEL_STAGE=stage, TEST_MODEL_WINERROR=str(winerror))

        def run(script, *args, stdin=""):
            return subprocess.run([sys.executable, str(HERE / script), *args],
                                  input=stdin, capture_output=True, text=True, env=env,
                                  cwd=tmp, timeout=30)
        build = run("indexer.py")
        query = run("query.py", "fixture", "--format", "json")
        mcp = run("mcp_server.py", stdin=json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "rag_query", "arguments": {"query": "fixture"}},
        }) + "\n")
        assert db.read_bytes() == before, "failed model load must not mutate the index"
        return build, query, mcp


def test_policy_error():
    for stage in ("import", "constructor"):
        build, query, mcp = exercise(stage, 4551)
        for cli in (build, query):
            assert cli.returncode == 1, cli
            assert "Windows Application Control" in cli.stderr, cli.stderr
            assert "Keep" in cli.stderr and "enabled" in cli.stderr, cli.stderr
            assert "Traceback" not in cli.stderr, cli.stderr
            assert not cli.stdout, cli.stdout
        assert mcp.returncode == 0, mcp
        error = json.loads(mcp.stdout)["error"]
        assert error["code"] == -32000, error
        assert "Windows Application Control" in error["message"], error
        assert "Keep" in error["message"] and "enabled" in error["message"], error


def test_other_loader_error_not_mislabeled():
    build, query, mcp = exercise("import", 126)
    for cli in (build, query):
        assert cli.returncode != 0, cli
        assert "synthetic c10.dll loader failure" in cli.stderr, cli.stderr
        assert "Windows Application Control" not in cli.stderr, cli.stderr
    assert "synthetic c10.dll loader failure" in json.loads(mcp.stdout)["error"]["message"]


def test_model_rate_limit():
    for stage in ("import", "constructor"):
        build, query, mcp = exercise(stage, 429)
        for cli in (build, query):
            assert cli.returncode == 1 and not cli.stdout
            assert "Traceback" not in cli.stderr
        error = json.loads(mcp.stdout)["error"]
        assert error["code"] == -32000
        for message in (build.stderr, query.stderr, error["message"]):
            assert "HTTP 429" in message and "Retry-After" in message
            assert "HF_HUB_OFFLINE" in message and "RAG_MODEL" in message
            assert "private-url" not in message


if __name__ == "__main__":
    test_model_rate_limit()
    print("ok  direct and wrapped HTTP 429")
    test_policy_error()
    print("ok  policy import and constructor failure")
    test_other_loader_error_not_mislabeled()
    print("ok  unrelated loader failure")
