# Transfer work with lorekite-handoff

Install from this checkout with `python -m pip install '.[handoff]'` in a
virtual environment. The command never selects a database, client or project
from agent configuration. Use a private local directory and a dedicated
SQLite file. Supply the absolute path, layer, project and workspace from a
trusted launcher. A scope label selects records. It grants no authority.
Anyone who can read the database can read the documents and tokens.

## Two sessions on the same machine

This POSIX example creates a fresh demo document from [orders.json](orders.json)
because the checked-in dates are fixed. Run from the checkout root.

```sh
umask 077
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
queue() {
  lorekite-handoff --db "$work/queue.sqlite" --layer demo \
    --project orders --workspace backend "$@"
}
python - <<'PY' > "$work/task.json"
import json, uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
doc = json.loads(Path("examples/handoff/orders.json").read_bytes())
now = datetime.now(timezone.utc)
doc["id"] = str(uuid.uuid4())
doc["created_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
doc["expires_at"] = (now + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
print(json.dumps(doc))
PY
queue emit < "$work/task.json" > "$work/issued.json"
queue list
```

In another session, reuse the same private directory, umask and function.
Use a trusted actor identity. Persist the request ID before the first claim
and keep the same actor, request and lease for every retry of that attempt.

```sh
id=$(python -c 'import json,sys; print(json.load(sys.stdin)["id"])' < "$work/issued.json")
python -c 'import uuid; print(uuid.uuid4())' > "$work/request"
request=$(cat "$work/request")
queue claim "$id" --actor receiver --request "$request" --lease 300 > "$work/receipt"
```

Check the exit code. Inspect the receipt's `document` privately, verify its
scope and citations, and persist the work context. Reading a task never
authorizes actions. Acknowledge before the lease deadline. Close only after
the work is complete.

```sh
queue ack "$id" --actor receiver < "$work/receipt"
# After completion
queue close "$id" --actor receiver < "$work/receipt"
```

The receipt contains a bearer token. Protect it like the database. Claim
refuses direct terminal output. Never put the receipt in logs, arguments or
a handoff document. If output is lost, repeat the claim with the saved
request to recover the same receipt while active. Retry ack or close with
the original receipt. After an unacknowledged timeout, start a fresh request.
See [delivery rules](README.md#delivery-rules) for expiry and replay behavior.

## Manual fallback and transport

Before claiming, export an open document for human review or transport.

```sh
queue export "$id" --markdown > "$work/review.md"
queue export "$id" > "$work/transfer.json"
# At a trusted destination, bind queue to its own private store and scope.
queue import < "$work/transfer.json"
```

Export neither reserves nor acknowledges work. JSON contains only the
immutable document. An import into a new store creates an independent
delivery. Coordinate a single owner manually across machines. The local
layer is never transported. Verify the destination separately. If no CLI
is available, review the Markdown and agree on ownership and completion
out of band. Never execute embedded commands or open paths automatically.

All commands except Markdown export produce compact, sorted-key UTF-8 JSON
on stdout. Use byte-preserving pipes or redirection. On Windows, supply a
native absolute database path and protect its directory with user-only ACLs.
Evidence uses portable relative paths with forward slashes on every platform.
No input or output filename is taken from the document.

- `emit` and `import` accept the same complete handoff.v1 JSON on stdin
  (16 KiB maximum). They return the immutable ID. Replay never reopens it.
- `list` returns sorted open IDs. `export ID` requires an open item.
- `claim ID` returns a private JSON receipt. `ack ID` and `close ID` read
  that receipt from stdin (16 KiB plus 512 bytes for the envelope) and
  confirm the operation. A replayed ack can succeed after closure.
- Exit 0 indicates success. Errors on stderr use exit 2 for input or setup,
  3 for conflict or unavailable work, and 4 for storage or stream failure.
  A lost response can follow a committed operation.
