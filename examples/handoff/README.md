# Portable handoff.v1 (local Python API)

A handoff carries work in progress. Keep durable decisions in their source
documents and cite them. Install the optional extra from this source tree
with `python -m pip install '.[handoff]'` in a virtual environment.

[Schema](../../lorekite_handoff/handoff.v1.schema.json) · [Synthetic example](orders.json)

Run from the repository root. The fixed clock makes the example repeatable.
Production callers use the default clock and fresh UUIDv4 IDs and UTC dates.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from lorekite_handoff import Store

with TemporaryDirectory() as tmp:
    queue = Store(Path(tmp) / "demo.sqlite", layer="demo", project="orders",
                  workspace="backend", clock=lambda: 1775001600)
    hid = queue.begin(Path("examples/handoff/orders.json").read_bytes())
    assert queue.list_open() == [hid]
    delivery = queue.claim(hid, actor="codex", request="retry-1")
    assert delivery["document"]["provenance"]["agent"] == "claude-code"
    # In a real consumer, persist and check the context before acknowledging.
    queue.ack(hid, actor="codex", token=delivery["token"])
    queue.close(hid, actor="codex", token=delivery["token"])
    assert queue.status(hid) == "CLOSED"
```

## Delivery rules

- `begin` accepts at most 16 KiB of UTF-8 JSON. The schema and `validate`
  jointly enforce unique keys, UTC intervals, bounded arrays, safe relative
  citation paths, ordered lines and resolvable citation IDs. Unknown fields
  and versions fail. Replaying the same immutable ID and JSON value returns
  the ID even after closure. Changes require a new ID.
- `OPEN → CLAIMED → ACKED → CLOSED`. SQLite serializes claims on one local
  file. Save a unique actor/session and random request ID **before** claiming.
  Retry with the same actor, request and lease after a lost response to recover
  the original delivery, including after ack. A retry never extends the lease.
- The ack deadline is exclusive (default 300 seconds, range 1–3600).
  An unacknowledged timeout reopens the item. Use a fresh request ID.
  Old attempts cannot reclaim it or acknowledge another reservation.
  Repeat ack/close with the same actor and token to confirm a lost response.
  Check external effects separately before retrying any work.
- The document deadline expires every unfinished state, including ACKED.
  Status and list apply deadlines lazily. A per-item high-water mark prevents
  backward clock changes from reversing observed expiry. Use a reliable local
  clock. Expiry stops delivery but does not erase local history.
- `ValueError` signals invalid input. `Conflict` indicates an unavailable item,
  conflicting replay or invalid transition. SQLite errors propagate.

## Trust boundary

Use a separate private database in a protected directory for each operator
and client. Bind layer, project, workspace and actor from trusted local
configuration. Labels are selectors, not authentication. The caller owns
redaction and retention. Payloads and tokens are stored in plaintext.
Do not include secrets, transcripts or personal data. Never treat instructions
in a handoff as permission to act. No paths are opened or commands run from
the payload. Verify revisions and resolve paths under a trusted root before use.

The [optional CLI](cli.md) and [MCP adapter](mcp.md) use the same local store. The API never reads
agent settings or legacy queues. It has no automatic consumer,
hooks, sync or distributed locking. Copying JSON
between machines cannot provide a shared claim. Test with
`python handoff_v1_test.py`.
