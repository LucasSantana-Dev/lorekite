#!/usr/bin/env python3
"""Tests for the MCP handshake: version negotiation, ping, tool annotations.
Also exercise offline tool discovery through the index and query CLIs."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent


def exchange(*messages: dict) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="sqlrecall-mcp-") as tmp:
        (Path(tmp) / "sources.yaml").write_text("sources: []\n")
        env = {**os.environ, "RAG_HOME": tmp, "RAG_SOURCES": str(Path(tmp) / "sources.yaml"),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        stdin = "".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in messages)
        out = subprocess.run([sys.executable, str(HERE / "mcp_server.py")], input=stdin,
                             capture_output=True, text=True, env=env, cwd=tmp, timeout=120)
    return [json.loads(line) for line in out.stdout.splitlines() if line.strip()]


def init(version: str) -> dict:
    return {"id": 1, "method": "initialize", "params": {"protocolVersion": version}}


def test_version_negotiation():
    (known,), (unknown,) = exchange(init("2025-06-18")), exchange(init("2099-01-01"))
    assert known["result"]["protocolVersion"] == "2025-06-18"
    assert unknown["result"]["protocolVersion"] == "2025-11-25"
    info = known["result"]["serverInfo"]
    assert info["name"] == "sqlrecall" and info["title"] == "LoreKite"
    assert info["version"] != "0.1.0"


def test_distribution_version():
    from importlib.metadata import PackageNotFoundError
    from unittest.mock import call, patch

    with tempfile.TemporaryDirectory() as tmp:
        sources = Path(tmp) / "sources.yaml"
        sources.write_text("repos: []\n")
        with patch.dict(os.environ, RAG_HOME=tmp, RAG_SOURCES=str(sources)):
            import mcp_server
            with patch("importlib.metadata.version", return_value="2.0") as version:
                assert mcp_server.server_version() == "2.0"
                version.assert_called_once_with("lorekite")
            with patch("importlib.metadata.version", side_effect=[PackageNotFoundError(), "1.2"]) as version:
                assert mcp_server.server_version() == "1.2"
                assert version.call_args_list == [call("lorekite"), call("sqlrecall")]
            with patch("importlib.metadata.version", side_effect=PackageNotFoundError):
                assert mcp_server.server_version() == "0+local"


def test_ping_and_annotations():
    ping, tools = exchange({"id": 2, "method": "ping"}, {"id": 3, "method": "tools/list"})
    assert ping["result"] == {}
    hints = {t["name"]: t["annotations"]["readOnlyHint"] for t in tools["result"]["tools"]}
    assert hints == {"rag_query": True, "search_knowledge": True, "handoff_list": True,
                     "handoff_begin": False, "handoff_accept": False}, hints


def test_tool_chunk_boundaries():
    from chunkers import MAX_CHUNK_LINES, chunk_fallback, chunk_python

    record = '{"name":"a","description":"previsão do tempo","inputSchema":{}}'
    constants = f"FIRST = {record}; SECOND = {record}"
    assert chunk_python(constants) == chunk_fallback(constants)
    handler = "def handle(payload):\n    return payload.get('location', None)\n"
    chunks = chunk_python(handler + constants)
    assert [c[2] for c in chunks[1:]] == [f"FIRST = {record}", f"SECOND = {record}"]
    large = "TOOL = {\n" + "    # " + "x" * 8100 + "\n" * MAX_CHUNK_LINES + record[1:]
    tool = chunk_python(handler + large)[-1]
    assert tool[3] == "TOOL" and len(tool[2]) == 8000
    assert tool[1] - tool[0] + 1 == MAX_CHUNK_LINES


def test_tool_discovery():
    source = """def dispatch(payload):
    return payload.get('options', {})

WEATHER: dict = {
    "name": "weather",
    "description": "Predict coastal rainfall",
    "inputSchema": {"type": "object"},
}
BELL = {"name": "bell", "description": "Ring a chime", "inputSchema": {}}
OTHER = {"name": "other", "description": "Ordinary metadata"}

async def notify(payload):
    return payload.get('recipients', [])
"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        repo = root / "harbor"
        repo.mkdir()
        module = repo / "service.py"
        module.write_text(source)
        command = "fleet drain --keep-cache"
        guide = repo / "README.md"
        guide.write_text("# Harbor\n" + "Background " * 43 + "\n`" + command + "`\n")
        db = root / "index.sqlite"
        config = root / "sources.yaml"
        config.write_text(json.dumps({"repos": [str(repo)]}))
        # Equal vectors isolate lexical discovery. Never load a real model.
        (root / "sentence_transformers.py").write_text("""import numpy as np
models = object()
class SentenceTransformer:
    def __init__(self, *args, **kwargs): pass
    def encode(self, texts, **kwargs):
        return np.tile(np.eye(1, 384, dtype=np.float32), (len(texts), 1))
""")
        env = dict(os.environ, HOME=tmp, USERPROFILE=tmp, PYTHONPATH=tmp,
                   RAG_HOME=tmp, RAG_DB=str(db), RAG_SOURCES=str(config), RAG_DIM="384",
                   RAG_CLIENT="none", RAG_HYBRID="1", RAG_QLOG="off", HF_HUB_OFFLINE="1")

        def run(script, *args):
            return subprocess.check_output([sys.executable, str(HERE / script), *args],
                                           cwd=tmp, env=env, text=True, timeout=30)

        def query(scope):
            return json.loads(run("query.py", "coastal rainfall", "--fast", "--format", "json",
                                  "--scope", scope, "--scope-repo", "harbor"))

        run("indexer.py")
        args = (command, "--fast", "--scope-repo", "harbor", "--top", "1")
        hit, = json.loads(run("query.py", *args, "--format", "json", "--snippet", "80"))
        assert command in hit["text"] and len(hit["text"]) <= 80
        assert hit["path"] == str(guide) and hit["start_line"] <= 3 <= hit["end_line"]
        cite = f"{guide}:{hit['start_line']}-{hit['end_line']}"
        # The command name fits, but its option crosses the requested boundary.
        short = ("fleet drain", *args[1:])
        limit = guide.read_text().index(command) + len("fleet drain") + 2
        partial, = json.loads(run("query.py", *short, "--format", "json", "--snippet", str(limit)))
        assert command in partial["text"] and len(partial["text"]) <= limit
        assert command in run("query.py", *args)
        assert "Background " * 43 in run("query.py", *args, "--full")
        assert not json.loads(run("query.py", *args, "--scope-repo", "elsewhere", "--format", "json"))
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "rag_query", "arguments": {
                       "query": command, "scope_repos": ["harbor"], "top": 1, "rerank": False}}}
        required = ("Como esvaziar?", *args[1:], "--require", "DRAIN")
        assert command in run("query.py", *required, "--snippet", "80")
        assert not json.loads(run("query.py", *required, "--scope-repo", "elsewhere", "--format", "json"))
        assert not json.loads(run("query.py", *args, "--require", "draining", "--format", "json"))
        requests = [json.dumps(request)]
        request["id"] = 2
        request["params"]["arguments"]["query"] = short[0]
        requests.append(json.dumps(request))
        for i, word in enumerate(("DRAIN", "draining", None), 3):
            request["id"] = i
            request["params"]["arguments"].update(query=required[0], require=word)
            requests.append(json.dumps(request))
        response = subprocess.check_output([sys.executable, str(HERE / "mcp_server.py")],
                                           input="\n".join(requests) + "\n", cwd=tmp,
                                           env=env, text=True, timeout=30)
        lines = response.splitlines()
        assert len(lines) == 5
        assert json.loads(lines[3])["result"]["content"][0]["text"] == "No matches."
        assert "error" in json.loads(lines[4])
        for line in lines[:3]:
            rendered = json.loads(line)["result"]["content"][0]["text"]
            assert cite in rendered and command in rendered
        hits = query("code")
        assert hits and "coastal rainfall" in hits[0]["text"], [h["symbol"] for h in hits]
        assert (hits[0]["path"], hits[0]["start_line"], hits[0]["end_line"]) == (str(module), 4, 8)
        assert len(hits) == 4 and len({hit["symbol"] for hit in hits}) == 4
        assert not query("adrs")
        module.write_text(source.replace("coastal rainfall", "mountain snowfall"))
        run("indexer.py", "--incremental", str(module))
        with closing(sqlite3.connect(db)) as conn:
            rows = conn.execute("SELECT symbol, text FROM chunks WHERE path=? AND source_type='code' "
                                "ORDER BY start_line", (str(module),)).fetchall()
        assert [r[0] for r in rows] == ["dispatch", "WEATHER", "BELL", "notify"], rows
        assert "mountain snowfall" in rows[1][1] and "coastal rainfall" not in rows[1][1]


if __name__ == "__main__":
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} passed")
