"""Real stdio servers, disposable checkouts and no model access."""
import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SERVER = HERE / "mcp_server.py"
LIST = ("tools/list", {})
LEGACY = {"handoff_begin", "handoff_list", "handoff_accept", "rag_query", "search_knowledge"}


def call(action, **args):
    return "tools/call", {"name": "handoff_v1_" + action, "arguments": args}


def result(response):
    return json.loads(response["result"]["content"][0]["text"])


def names(response):
    return {t["name"] for t in response["result"]["tools"]}


def test_servers(tmp):
    orders, other = tmp / "orders", tmp / "other"
    for repo in (orders, other):
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
    sources = tmp / "sources.yaml"
    sources.write_text(json.dumps({"repos": [str(orders), str(other)],
                                   "clients": {"demo": {"roots": [str(orders), str(other)]}}}))
    (tmp / "sentence_transformers.py").write_text("raise ImportError('offline test')")

    def run(*calls, cwd=orders, crash=False, **env):
        settings = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "RAG_"))}
        settings.update(RAG_HOME=str(tmp), RAG_SOURCES=str(sources), PYTHONPATH=str(tmp),
                        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAG_HANDOFF_V1="on",
                        RAG_HANDOFF_ACTOR="receiver", RAG_HANDOFF_WORKSPACE="backend")
        settings.update(env)
        data = "".join(json.dumps({"jsonrpc": "2.0", "id": i, "method": m, "params": p}) + "\n"
                       for i, (m, p) in enumerate(calls))
        cmd = [sys.executable, str(SERVER)]
        if crash:
            # Kill after Store.claim commits but before the transport writes its response.
            cmd = [sys.executable, "-c", f"import os, sys; sys.path.insert(0, {str(HERE)!r}); "
                   "import mcp_server as m; m._respond = lambda *a, **kw: os._exit(77 if 'result' in kw else 1); "
                   "m.main()"]
        proc = subprocess.run(cmd, input=data, text=True, cwd=cwd,
                              env=settings, capture_output=True, check=not crash, timeout=30)
        if crash:
            assert proc.returncode == 77 and not proc.stdout
            return
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        assert len(replies) == len(calls)
        assert "sensitive" not in proc.stderr + proc.stdout
        for reply in replies:
            if "content" in reply.get("result", {}) and "token" in str(reply):
                assert result(reply)["token"] not in proc.stderr
        return replies

    doc = json.loads((HERE / "examples/handoff/orders.json").read_text())
    now = datetime.now(timezone.utc)
    for field, days in (("created_at", -1), ("expires_at", 1)):
        doc[field] = (now + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    hid = doc["id"]
    begin = call("begin", document=json.dumps(doc))
    listing = call("list")
    claim = call("claim", id=hid, request="attempt-1", lease=120)
    for env in ({"RAG_HANDOFF_V1": "off"}, {"RAG_CLIENT": "none"}, {"RAG_CLIENT": "unknown"},
                {"cwd": tmp}, {"RAG_HANDOFF_ACTOR": ""}):
        tools, denied = run(LIST, begin, **env)
        assert names(tools) == LEGACY and denied["error"]["code"] == -32601
    assert not (tmp / "handoff-v1").exists()

    if os.name != "posix":
        tools, denied = run(LIST, begin)
        assert names(tools) == LEGACY and "error" in denied
        return

    folder = tmp / "handoff-v1"
    folder.mkdir(mode=0o700)
    folder.chmod(0o755)
    assert "error" in run(begin)[0]
    assert not list(folder.iterdir()) and stat.S_IMODE(folder.stat().st_mode) == 0o755
    folder.chmod(0o700)
    folder.rmdir()
    folder.symlink_to(orders)
    assert "error" in run(begin)[0]
    folder.unlink()

    tools, created, opened = run(LIST, begin, listing, RAG_HANDOFF_ACTOR="sender")
    assert names(tools) == LEGACY | {"handoff_v1_" + a for a in ("begin", "list", "claim", "ack", "close")}
    assert result(created) == {"id": hid} and result(opened)["ids"] == [hid]
    db, = folder.glob("*.sqlite")
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    from lorekite_handoff.mcp import _check_private
    with patch("os.geteuid", return_value=os.geteuid() + 1):
        for target in (folder, db):
            try:
                _check_private(target, directory=target == folder)
            except PermissionError:
                continue
            raise AssertionError("accepted foreign owner")
    saved = db.rename(folder / "saved")
    db.symlink_to(saved)
    assert "error" in run(listing)[0] and db.is_symlink()
    db.unlink()
    saved.rename(db)
    db.chmod(0o644)
    assert "error" in run(listing)[0] and stat.S_IMODE(db.stat().st_mode) == 0o644
    db.chmod(0o600)
    for suffix in ("-wal", "-shm", "-journal"):
        side = Path(str(db) + suffix)
        side.touch()
        side.chmod(0o644)
        assert "error" in run(listing)[0] and stat.S_IMODE(side.stat().st_mode) == 0o644
        side.unlink()
        side.symlink_to(db)
        assert "error" in run(listing)[0] and side.is_symlink()
        side.unlink()
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        conn.execute("SELECT count(*) FROM handoff_v1").fetchone()
        assert result(run(listing)[0])["ids"] == [hid]
        for suffix in ("-wal", "-shm"):
            assert stat.S_IMODE(Path(str(db) + suffix).stat().st_mode) == 0o600
    finally:
        conn.close()

    for env in ({"cwd": other}, {"RAG_HANDOFF_WORKSPACE": "frontend"}):
        empty, wrong, denied = run(listing, begin, claim, **env)
        assert not result(empty)["ids"] and "error" in wrong and "error" in denied
    for reply in run(call("list", cwd=str(other)), call("claim", id=hid, request="a", actor="sender"),
                     call("begin", document=json.dumps(doc) + " " * 16384), call("claim", id=hid, request="b", lease=0)):
        assert "error" in reply

    # Process exits after committing. The next process has only the saved request.
    run(claim, crash=True)
    assert not result(run(listing)[0])["ids"]
    lost = result(run(claim)[0])
    empty, replay = run(listing, claim)
    assert not result(empty)["ids"] and result(replay) == lost and lost["document"] == doc
    ack = call("ack", id=hid, token=lost["token"])
    close = call("close", id=hid, token=lost["token"])
    assert all("error" in r for r in run(claim, ack, RAG_HANDOFF_ACTOR="other"))
    assert all("error" in r for r in run(close, call("ack", id=hid, token="sensitive")))
    assert [result(r)["state"] for r in run(ack, ack, close, close)] == ["ACKED"] * 2 + ["CLOSED"] * 2
    assert "error" in run(claim)[0]

    # Local CLI and MCP share the very same scoped file. Receipts stay in pipes.
    def cli(*args, payload=None):
        cmd = [sys.executable, str(HERE / "lorekite_handoff_cli.py"), "--db", str(db),
               "--layer", "demo", "--project", "orders", "--workspace", "backend", *args]
        proc = subprocess.run(cmd, input=json.dumps(payload), cwd=tmp, text=True,
                              capture_output=True, check=True, timeout=30)
        assert not proc.stderr
        return json.loads(proc.stdout)

    doc["id"] = hid = str(uuid.uuid4())
    assert cli("emit", payload=doc)["id"] == hid
    receipt = result(run(call("claim", id=hid, request="from-cli"))[0])
    assert receipt["document"] == doc
    for action, expected in (("ack", "ACKED"), ("close", "CLOSED")):
        assert result(run(call(action, id=hid, token=receipt["token"]))[0])["state"] == expected
    doc["id"] = hid = str(uuid.uuid4())
    assert result(run(call("begin", document=json.dumps(doc)))[0])["id"] == hid
    receipt = cli("claim", hid, "--actor", "local", "--request", "from-mcp")
    assert receipt["document"] == doc
    for action, expected in (("ack", "ACKED"), ("close", "CLOSED")):
        assert cli(action, hid, "--actor", "local", payload=receipt)["operation"] == expected

    (tmp / "jsonschema.py").write_text("raise ImportError('missing optional extra')")
    tools, denied, legacy = run(LIST, claim, ("tools/call", {"name": "handoff_list", "arguments": {}}))
    assert names(tools) == LEGACY and "error" in denied and "result" in legacy


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        test_servers(Path(folder).resolve())
    print("ok  handoff.v1 MCP isolation, delivery and restart")
