#!/usr/bin/env python3
"""Exercise query device selection and Windows loader errors without loading torch."""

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


def test_query_cpu():
    from unittest.mock import Mock, patch

    with tempfile.TemporaryDirectory() as tmp:
        sources = Path(tmp) / "sources.yaml"
        sources.write_text("repos: []\n")
        st = Mock()
        with patch.dict(sys.modules, {"sentence_transformers": st, "huggingface_hub": Mock()}), \
             patch.dict(os.environ, {"RAG_HOME": tmp, "RAG_SOURCES": str(sources)}, clear=True):
            import retrieval

            for setting, expected in [(None, {}), ("off", {}), ("on", {"device": "cpu"})]:
                if setting is not None:
                    os.environ["RAG_QUERY_CPU"] = setting
                for fallback in (False, True):
                    loader = st.SentenceTransformer = Mock()
                    if fallback:
                        loader.side_effect = [TypeError("embedding_dimension"), object()]
                    with patch.object(retrieval, "_model", None):
                        assert retrieval._get_model() is retrieval._get_model()
                    assert loader.call_count == 1 + int(fallback)
                    first = loader.call_args_list[0]
                    assert first.args == (retrieval.MODEL_NAME,) and first.kwargs == expected, first
                    if fallback:
                        assert loader.call_args.kwargs == dict(expected, modules=[
                            st.models.Transformer.return_value, st.models.Pooling.return_value,
                            st.models.Normalize.return_value])


if __name__ == "__main__":
    test_query_cpu()
    print("ok  query CPU selection and fallback")
    test_policy_error()
    print("ok  policy import and constructor failure")
    test_other_loader_error_not_mislabeled()
    print("ok  unrelated loader failure")
