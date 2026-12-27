"""Synthetic contract checks. No agent configuration, retrieval model or user database."""

import json
import sqlite3
import tempfile
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

from jsonschema import Draft202012Validator

from lorekite_handoff import Conflict, Store, validate

ROOT = Path(__file__).resolve().parent
RAW = (ROOT / "examples/handoff/orders.json").read_bytes()
DOC = json.loads(RAW)
ID = DOC["id"]
START = 1775001600  # 2026-04-01T00:00:00Z
END = START + 14 * 86400
CLAIM = dict(actor="codex", request="retry-1", lease=10)


def changed(**fields):
    return json.dumps({**DOC, **fields}).encode()


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "queue.sqlite"
        self.now = START
        self.store = self.connect()

    def connect(self, layer="one", project="orders", workspace="backend"):
        return Store(self.path, layer=layer, project=project, workspace=workspace, clock=lambda: self.now)

    def test_schema(self):
        schema = json.loads((ROOT / "lorekite_handoff/handoff.v1.schema.json").read_bytes())
        Draft202012Validator.check_schema(schema)
        self.assertEqual(validate(RAW), DOC)
        self.assertEqual(validate(RAW.ljust(16384)), DOC)
        for raw in (
            RAW.ljust(16385),
            b'{"x":1,"x":2}',
            b"[" * 2000 + b"]" * 2000,
            b"\xff",
            changed(schema="handoff.v2"),
            changed(authorize=True),
            changed(objective=" "),
            changed(expires_at=DOC["created_at"]),
            changed(created_at="2026-02-31T00:00:00Z"),
            changed(evidence=[]),
            changed(evidence=DOC["evidence"] * 2),
            changed(next_action="bad\x00data"),
        ):
            with self.assertRaises(ValueError):
                validate(raw)

    def test_references(self):
        for path in (
            "../notes",
            "/tmp/file",
            "a/../b",
            "https://x",
            "C:/x",
            "a\\b",
            "file://host",
            "a/%2e%2e/b",
            "a//b",
            "NUL.txt",
            "a/b\n",
            "a./b",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate(changed(evidence=[dict(DOC["evidence"][0], path=path)]))
        with self.assertRaises(ValueError):
            validate(changed(evidence=[dict(DOC["evidence"][0], lines=[7, 3])]))

    def test_idempotent_document_and_inert_text(self):
        marker = self.path.parent / "should-not-run"
        raw = changed(next_action=f"touch {marker}")
        self.assertEqual(self.store.begin(raw), ID)
        self.assertEqual(self.connect().begin(json.dumps(json.loads(raw), sort_keys=True).encode()), ID)
        with self.assertRaises(Conflict):
            self.store.begin(RAW)
        self.assertEqual(self.store.list_open(), [ID])
        self.store.claim(ID, **CLAIM)
        self.assertFalse(marker.exists())

    def test_commit_then_lost_response(self):
        self.store.begin(RAW)
        first = self.store.claim(ID, **CLAIM)
        self.now += 4
        self.assertEqual(self.connect().claim(ID, **CLAIM), first)
        with self.assertRaises(Conflict):
            self.store.claim(ID, **{**CLAIM, "lease": 11})
        owner = dict(actor="codex", token=first["token"])
        with self.assertRaises(Conflict):
            self.store.close(ID, **owner)
        with self.assertRaises(Conflict):
            self.store.ack(ID, actor="another", token=first["token"])
        self.store.ack(ID, **owner)
        self.now += 30
        self.assertEqual(self.connect().ack(ID, **owner), "ACKED")
        self.assertEqual(self.connect().claim(ID, **CLAIM), first)
        self.assertEqual(self.store.list_open(), [])
        self.store.close(ID, **owner)
        self.assertEqual(self.connect().close(ID, **owner), "CLOSED")
        self.store.ack(ID, **owner)
        self.store.begin(RAW)
        self.assertEqual(self.store.status(ID), "CLOSED")
        with self.assertRaises(Conflict):
            self.store.claim(ID, **CLAIM)

    def test_worker_dies_before_delivery(self):
        self.store.begin(RAW)
        worker = """
import os, sys
from lorekite_handoff import Store
q = Store(sys.argv[1], layer="one", project="orders", workspace="backend", clock=lambda: 1775001600)
q.claim(sys.argv[2], actor="codex", request="retry-1", lease=10)
os._exit(42)
"""
        proc = subprocess.run([sys.executable, "-c", worker, str(self.path), ID], cwd=ROOT)
        self.assertEqual(proc.returncode, 42)
        self.now += 5
        restored = self.connect().claim(ID, **CLAIM)
        self.assertEqual(restored["lease_until"], START + 10)
        self.assertEqual(restored["document"], DOC)
        self.store.ack(ID, actor="codex", token=restored["token"])
        self.now = END
        self.assertEqual(self.store.status(ID), "EXPIRED")

    def test_timeout_and_stale_attempt(self):
        self.store.begin(RAW)
        token = self.store.claim(ID, **CLAIM)["token"]
        self.now += 10
        with self.assertRaises(Conflict):
            self.store.ack(ID, actor="codex", token=token)
        self.now -= 1
        self.assertEqual(self.connect().list_open(), [ID])
        with self.assertRaises(Conflict):
            self.store.claim(ID, **CLAIM)
        self.now += 1
        second = self.store.claim(ID, actor="codex", request="retry-2")
        self.assertNotEqual(second["token"], token)
        with self.assertRaises(Conflict):
            self.store.ack(ID, actor="codex", token=token)
        self.store.ack(ID, actor="codex", token=second["token"])

    def test_clock_and_expiry(self):
        for invalid in (START - 1, END, float("nan"), float("inf")):
            self.now = invalid
            with self.assertRaises(ValueError):
                self.store.begin(RAW)
        self.now = END - 1
        self.store.begin(RAW)
        self.assertEqual(self.store.claim(ID, **CLAIM)["lease_until"], END)
        self.now = END
        with self.assertRaises(Conflict):
            self.store.claim(ID, **CLAIM)
        self.now = START
        self.assertEqual(self.connect().status(ID), "EXPIRED")
        self.assertEqual(self.store.list_open(), [])

    def test_expiry_survives_replay_and_refusal(self):
        for expected, start in (("EXPIRED", END - 1), ("OPEN", START)):
            for action in ("begin", "conflict", "invalid_actor", "bad_claim", "wrong_token"):
                with self.subTest(expected=expected, action=action):
                    layer = f"{expected}:{action}"
                    queue = self.connect(layer)
                    self.now = start
                    queue.begin(RAW)
                    first = queue.claim(ID, **CLAIM)
                    self.now = first["lease_until"]
                    if action == "begin":
                        self.assertEqual(queue.begin(RAW), ID)
                    elif action == "conflict":
                        with self.assertRaises(Conflict):
                            queue.begin(changed(objective="changed"))
                    elif action == "invalid_actor":
                        with self.assertRaises(ValueError):
                            queue.ack(ID, actor="", token=first["token"])
                    elif action == "bad_claim":
                        with self.assertRaises(ValueError):
                            queue.claim(ID, actor="codex", request="")
                    else:
                        with self.assertRaises(Conflict):
                            queue.ack(ID, actor="codex", token="wrong")

                    self.now = start
                    reopened = self.connect(layer)
                    with self.assertRaises(Conflict):
                        reopened.claim(ID, **CLAIM)
                    for advance in (reopened.ack, reopened.close):
                        with self.assertRaises(Conflict):
                            advance(ID, actor="codex", token=first["token"])
                    self.assertEqual(reopened.status(ID), expected)

    def test_listing_expires_acknowledged_document(self):
        self.store.begin(RAW)
        first = self.store.claim(ID, **CLAIM)
        self.store.ack(ID, actor="codex", token=first["token"])
        self.now = END
        self.assertEqual(self.store.list_open(), [])
        self.now = START
        self.assertEqual(self.connect().status(ID), "EXPIRED")

    def test_refusal_cannot_age_another_scope(self):
        self.store.begin(RAW)
        first = self.store.claim(ID, **CLAIM)
        self.now = END
        other = self.connect(layer="other")
        with self.assertRaises(ValueError):
            other.ack(ID, actor="", token=first["token"])
        with self.assertRaises(ValueError):
            self.store.begin(changed(scope={"project_id": "foreign", "workspace": "backend"}))
        self.now = START
        self.assertEqual(self.connect().claim(ID, **CLAIM), first)

    def test_race(self):
        self.store.begin(RAW)
        actors = [f"worker{i}" for i in range(12)]
        barrier = Barrier(len(actors))

        def worker(actor):
            store = self.connect()
            barrier.wait(timeout=5)
            try:
                return store.claim(ID, actor=actor, request="same")["token"]
            except Conflict:
                return None

        with ThreadPoolExecutor(len(actors)) as pool:
            self.assertEqual(sum(map(bool, pool.map(worker, actors))), 1)
        self.assertEqual(self.store.status(ID), "CLAIMED")

    def test_scope_and_legacy(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE handoffs(id TEXT, state TEXT)")
            db.execute("INSERT INTO handoffs VALUES (?, 'open')", (ID,))
        self.store.begin(RAW)
        for other in (self.connect(layer="two"), self.connect(project="other"), self.connect(workspace="ui")):
            self.assertEqual(other.list_open(), [])
            with self.assertRaises(Conflict):
                other.claim(ID, **CLAIM)
        with self.assertRaises(ValueError):
            self.connect(project="other").begin(RAW)
        a, b = self.connect("a:b", "c"), self.connect("a", "b:c")
        a.begin(changed(scope={"project_id": "c", "workspace": "backend"}))
        self.assertEqual(b.list_open(), [])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT * FROM handoffs").fetchall(), [(ID, "open")])


if __name__ == "__main__":
    from handoff_cli_test import HandoffCLI

    unittest.main()
