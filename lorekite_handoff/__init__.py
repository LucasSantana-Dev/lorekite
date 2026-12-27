"""Opt-in handoff.v1 local API. No hooks, defaults, model or user configuration."""

import json
import math
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager, suppress
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

from jsonschema import Draft202012Validator

_SCHEMA = json.loads(files(__package__).joinpath("handoff.v1.schema.json").read_text("utf-8"))
_VALIDATOR = Draft202012Validator(_SCHEMA)
_KEY = re.compile(_SCHEMA["$defs"]["key"]["pattern"])
_LIMIT = 16 * 1024


class Conflict(Exception):
    """Unavailable handoff, lost ownership or conflicting replay."""


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _invalid_number(_):
    raise ValueError("only integers allowed")


def _utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def _check_strings(value):
    if isinstance(value, str):
        value.encode("utf-8")
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValueError("control character")
    elif isinstance(value, (list, dict)):
        for child in value.values() if isinstance(value, dict) else value:
            _check_strings(child)


def validate(raw: bytes) -> dict:
    """Parse a bounded UTF-8 document. Never resolve files or execute its contents."""
    if not isinstance(raw, bytes) or len(raw) > _LIMIT:
        raise ValueError("expected at most 16 KiB of UTF-8 JSON")
    try:
        doc = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_object,
            parse_float=_invalid_number,
            parse_constant=_invalid_number,
        )
        # Reject unpaired surrogates, escaped control characters and deep JSON.
        _check_strings(doc)
    except (UnicodeError, RecursionError, ValueError, OverflowError):
        raise ValueError("invalid JSON") from None
    if not _VALIDATOR.is_valid(doc):
        raise ValueError("invalid handoff.v1")
    if _utc(doc["created_at"]) >= _utc(doc["expires_at"]):
        raise ValueError("invalid interval")
    seen = set()
    for item in doc["evidence"]:
        if item["id"] in seen or item["lines"][0] > item["lines"][1]:
            raise ValueError("invalid citation")
        for part in item["path"].split("/"):
            if part.endswith(".") or re.fullmatch(
                r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", part.split(".")[0], re.I
            ):
                raise ValueError("unsafe reference")
        seen.add(item["id"])
    if any(set(d["evidence"]) - seen for d in doc["decisions"]):
        raise ValueError("unknown citation")
    return doc


def _key(value):
    if not isinstance(value, str) or not _KEY.fullmatch(value):
        raise ValueError("invalid local identifier")
    return value


class Store:
    """Private local file. The caller supplies a trusted scope and actor binding."""

    def __init__(self, path, *, layer, project, workspace, clock=time.time):
        if not str(path) or str(path) == ":memory:":
            raise ValueError("a persistent SQLite file is required")
        self.path = Path(path).resolve()
        self.scope = tuple(map(_key, (layer, project, workspace)))
        self.clock = clock
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS handoff_v1(
                    layer TEXT, project TEXT, workspace TEXT, id TEXT,
                    payload TEXT NOT NULL, expires REAL NOT NULL, observed REAL NOT NULL,
                    state TEXT NOT NULL, actor TEXT, request TEXT, token TEXT, deadline REAL,
                    PRIMARY KEY(layer, project, workspace, id));
                CREATE TABLE IF NOT EXISTS handoff_v1_attempt(
                    layer TEXT, project TEXT, workspace TEXT, id TEXT,
                    actor TEXT, request TEXT, lease INTEGER,
                    PRIMARY KEY(layer, project, workspace, id, actor, request));
            """)

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            if type(now) not in (int, float) or not math.isfinite(now):
                raise ValueError("invalid clock")
            yield db, now

    def begin(self, raw: bytes) -> str:
        doc = validate(raw)
        if doc["scope"] != dict(zip(("project_id", "workspace"), self.scope[1:])):
            raise ValueError("scope mismatch")
        key = (*self.scope, doc["id"])
        payload = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        expires = _utc(doc["expires_at"])
        with self._transaction() as (db, now):
            old = db.execute("SELECT * FROM handoff_v1 WHERE " + _WHERE, key).fetchone()
            if old:
                self._tick(db, now, key, old)
            elif not _utc(doc["created_at"]) <= now < expires:
                raise ValueError("outside validity interval")
            else:
                db.execute(
                    """INSERT INTO handoff_v1
                    (layer, project, workspace, id, payload, expires, observed, state)
                    VALUES (?,?,?,?,?,?,?,'OPEN')""",
                    (*key, payload, expires, now),
                )
        # Reject a conflicting replay only after committing the observed deadline.
        if old and old["payload"] != payload:
            raise Conflict("immutable handoff id")
        return doc["id"]

    def _observe(self, db, now, key):
        # Persist even on a refused operation. A backward clock must not revive a lease.
        row = db.execute("SELECT * FROM handoff_v1 WHERE " + _WHERE, key).fetchone()
        if not row:
            raise Conflict("unavailable")
        return self._tick(db, now, key, row)

    @staticmethod
    def _tick(db, now, key, row):
        now = max(now, row["observed"])
        state = row["state"]
        if state != "CLOSED" and now >= row["expires"]:
            state = "EXPIRED"
        elif state == "CLAIMED" and now >= row["deadline"]:
            state = "OPEN"
        db.execute("UPDATE handoff_v1 SET observed=?, state=? WHERE " + _WHERE, (now, state, *key))
        return row, state, now

    def status(self, hid):
        with self._transaction() as (db, now):
            return self._observe(db, now, (*self.scope, _key(hid)))[1]

    def read_open(self, hid):
        """Return a scoped document without delivering or extending a claim."""
        with self._transaction() as (db, now):
            row, state, _ = self._observe(db, now, (*self.scope, _key(hid)))
            if state == "OPEN":
                return validate(row["payload"].encode("utf-8"))
        raise Conflict("unavailable")

    def list_open(self):
        with self._transaction() as (db, now):
            rows = db.execute(
                """SELECT id FROM handoff_v1 WHERE layer=? AND project=?
                AND workspace=? AND state IN ('OPEN','CLAIMED','ACKED') ORDER BY id""",
                self.scope,
            ).fetchall()
            return [r["id"] for r in rows if self._observe(db, now, (*self.scope, r["id"]))[1] == "OPEN"]

    def _operation_key(self, hid, actor, *fields, lease=300):
        key = (*self.scope, _key(hid))
        try:
            _key(actor)
            for field in fields:
                _key(field)
            if type(lease) is not int or not 1 <= lease <= 3600:
                raise ValueError("invalid lease")
        except ValueError:
            # Observe only this bound scope. A malformed operation must neither
            # roll back expiry nor reveal whether a matching item exists.
            with suppress(Conflict):
                self.status(hid)
            raise
        return key

    def claim(self, hid, *, actor, request, lease=300):
        """Persist actor and request before calling. Replay recovers an active delivery."""
        key = self._operation_key(hid, actor, request, lease=lease)
        attempt = (*key, actor, request)
        with self._transaction() as (db, now):
            row, state, observed = self._observe(db, now, key)
            old = db.execute(
                "SELECT lease FROM handoff_v1_attempt WHERE " + _WHERE + " AND actor=? AND request=?", attempt
            ).fetchone()
            if old is None and state == "OPEN" and now >= observed:
                token = secrets.token_hex(32)
                deadline = min(now + lease, row["expires"])
                db.execute("INSERT INTO handoff_v1_attempt VALUES (?,?,?,?,?,?,?)", (*attempt, lease))
                db.execute(
                    """UPDATE handoff_v1 SET state='CLAIMED', actor=?, request=?,
                    token=?, deadline=? WHERE """
                    + _WHERE,
                    (actor, request, token, deadline, *key),
                )
            elif (
                old
                and old["lease"] == lease
                and state in ("CLAIMED", "ACKED")
                and (actor, request) == (row["actor"], row["request"])
            ):
                token, deadline = row["token"], row["deadline"]
            else:
                token = None
        if not token:
            raise Conflict("unavailable or stale request")
        return {"token": token, "lease_until": deadline, "document": json.loads(row["payload"])}

    def _advance(self, hid, actor, token, target):
        key = self._operation_key(hid, actor)
        with self._transaction() as (db, now):
            row, state, _ = self._observe(db, now, key)
            if (
                row["actor"] == actor
                and isinstance(token, str)
                and token.isascii()
                and row["token"]
                and secrets.compare_digest(row["token"], token)
            ):
                if state == target or (target == "ACKED" and state == "CLOSED"):
                    return target
                if (state, target) in {("CLAIMED", "ACKED"), ("ACKED", "CLOSED")}:
                    db.execute("UPDATE handoff_v1 SET state=? WHERE " + _WHERE, (target, *key))
                    return target
        raise Conflict("invalid transition or stale claim")

    def ack(self, hid, *, actor, token):
        return self._advance(hid, actor, token, "ACKED")

    def close(self, hid, *, actor, token):
        return self._advance(hid, actor, token, "CLOSED")


_WHERE = "layer=? AND project=? AND workspace=? AND id=?"
