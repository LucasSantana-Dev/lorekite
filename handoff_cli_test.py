"""Process-level handoff checks using private temporary stores only."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lorekite_handoff import Store

ROOT = Path(__file__).resolve().parent


class HandoffCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "private queue.sqlite"
        self.doc = json.loads((ROOT / "examples/handoff/orders.json").read_bytes())
        now = datetime.now(timezone.utc)
        for field, delta in (("created_at", -60), ("expires_at", 3600)):
            self.doc[field] = (now + timedelta(seconds=delta)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.raw = json.dumps(self.doc).encode()
        self.id = self.doc["id"]

    def cli(self, *args, data=b"", layer="demo", db=None, code=0):
        p = subprocess.run([
            sys.executable, "-m", "lorekite_handoff_cli", "--db", str(db or self.db),
            "--layer", layer, "--project", "orders", "--workspace", "backend", *args,
        ], input=data, capture_output=True, cwd=ROOT, timeout=15)
        self.assertEqual(p.returncode, code, p.stderr)
        if code:
            self.assertFalse(p.stdout)
            self.assertIn("error", json.loads(p.stderr))
        else:
            self.assertFalse(p.stderr)
        return p.stdout if not code else p.stderr

    def test_lost_delivery_and_replay(self):
        created = self.cli("emit", data=self.raw)
        self.assertEqual(json.loads(created)["id"], self.id)
        claim = ("claim", self.id, "--actor", "receiver", "--request", "session-1")
        # Process exited after commit. Recover exactly the same delivery in another.
        receipt = self.cli(*claim)
        self.assertEqual(receipt, self.cli(*claim))
        self.assertEqual(json.loads(receipt)["document"], self.doc)
        self.assertEqual(json.loads(self.cli("list")), [])
        self.cli("export", self.id, code=3)
        self.cli(*claim, "--lease", "2", code=3)
        self.cli("ack", self.id, "--actor", "other", data=receipt, code=3)
        self.cli("ack", self.id, "--actor", "receiver", layer="other", data=receipt, code=3)
        for verb in ("ack", "close"):
            args = (verb, self.id, "--actor", "receiver")
            first = self.cli(*args, data=receipt)
            self.assertEqual(first, self.cli(*args, data=receipt))
            self.assertNotIn(json.loads(receipt)["token"].encode(), first)
        self.assertEqual(self.cli("import", data=self.raw), created)
        self.assertEqual(json.loads(self.cli("list")), [])

    def test_broken_claim_pipe(self):
        self.cli("emit", data=self.raw)
        claim = ("claim", self.id, "--actor", "receiver", "--request", "lost-output")
        command = [sys.executable, "-m", "lorekite_handoff_cli", "--db", str(self.db),
                   "--layer", "demo", "--project", "orders", "--workspace", "backend", *claim]
        for errors in (subprocess.PIPE, subprocess.STDOUT):
            with self.subTest(stderr=errors):
                reader, writer = os.pipe()
                os.close(reader)  # No race between writing the receipt and losing the reader.
                with os.fdopen(writer, "wb") as broken:
                    p = subprocess.run(command, cwd=ROOT, stdout=broken, stderr=errors, timeout=15)
                self.assertEqual(p.returncode, 4)
                if errors == subprocess.PIPE:
                    self.assertEqual(p.stderr, b'{"error":"storage or stream failure"}\n')
        self.assertEqual(json.loads(self.cli("list")), [])
        with closing(sqlite3.connect(self.db)) as db:
            token, deadline = db.execute("SELECT token, deadline FROM handoff_v1").fetchone()
        receipt = self.cli(*claim)
        recovered = json.loads(receipt)
        self.assertTrue(recovered["token"] == token)
        self.assertEqual(recovered["lease_until"], deadline)
        self.cli("ack", self.id, "--actor", "receiver", data=receipt)
        self.cli("close", self.id, "--actor", "receiver", data=receipt)

    def test_expired_delivery(self):
        self.cli("emit", data=self.raw)
        claim = ("claim", self.id, "--actor", "receiver", "--request", "attempt")
        receipt = self.cli(*claim)
        deadline = json.loads(receipt)["lease_until"]
        store = Store(self.db, layer="demo", project="orders", workspace="backend",
                      clock=lambda: deadline)
        self.assertEqual(store.status(self.id), "OPEN")
        self.cli(*claim, code=3)
        self.cli("ack", self.id, "--actor", "receiver", data=receipt, code=3)

    def test_portable_export(self):
        self.doc["objective"] = "<img src=x> café"
        self.cli("import", data=json.dumps(self.doc).encode())
        self.assertEqual(json.loads(self.cli("list", layer="elsewhere")), [])
        self.cli("export", self.id, layer="elsewhere", code=3)
        raw = self.cli("export", self.id)
        self.assertEqual(json.loads(raw), self.doc)
        self.assertEqual(raw, self.cli("export", self.id))
        self.assertNotIn(b'"token"', raw)
        md = self.cli("export", self.id, "--markdown").decode()
        self.assertIn("\n    <img src=x> café", md)
        self.assertIn("src/orders.py:42-58", md)
        self.assertEqual(json.loads(self.cli("list")), [self.id])
        self.cli("import", data=self.raw, code=3)
        other = self.db.with_name("second.sqlite")
        self.cli("import", db=other, data=raw)
        self.assertEqual(self.cli("export", self.id, db=other), raw)

    def test_private_file(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TABLE unrelated (id)")
        before = self.db.read_bytes()
        self.cli("emit", data=self.raw, code=2)
        self.assertEqual(self.db.read_bytes(), before)
        target = self.db.with_name("fresh.sqlite")
        self.cli("emit", db=target, data=self.raw)
        if sys.platform != "win32":
            self.assertEqual(target.stat().st_mode & 0o077, 0)
            alias = self.db.with_name("alias.sqlite")
            alias.symlink_to(target)
            self.cli("list", db=alias, code=2)

    def test_missing_extra(self):
        p = subprocess.run([
            sys.executable, "-c",
            "import sys; sys.modules['jsonschema'] = None; "
            "from lorekite_handoff_cli import main; sys.exit(main())",
            "--db", str(self.db),
            "--layer", "demo", "--project", "orders", "--workspace", "backend", "list",
        ], cwd=ROOT, capture_output=True, timeout=15)
        self.assertEqual(p.returncode, 2)
        self.assertIn(".[handoff]", json.loads(p.stderr)["error"])
        self.assertFalse(self.db.exists())

    def test_rejected_inputs(self):
        for path in (r"C:\orders\note.txt", r"..\other", "/tmp/note", "../other", "NUL.txt"):
            self.doc["evidence"][0]["path"] = path
            self.cli("import", data=json.dumps(self.doc).encode(), code=2)
        self.cli("emit", data=self.raw.ljust(16385), code=2)
        self.cli("emit", db="relative.sqlite", data=self.raw, code=2)
        self.cli("emit", data=self.raw.replace(b'"orders"', b'"other"'), code=2)
        self.cli("emit", data=self.raw)
        secret = b"x" * 64
        err = self.cli("ack", self.id, "--actor", "reader", data=secret, code=2)
        self.assertNotIn(secret, err)
        self.assertEqual(json.loads(self.cli("list")), [self.id])


if __name__ == "__main__":
    unittest.main()
