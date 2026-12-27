# Local structured handoffs over MCP

Install `python -m pip install '.[handoff]'` in a virtual environment.
Start the stdio server **inside** a Git checkout registered by absolute path
in `sources.yaml`. For the [orders example](orders.json), use a checkout
named `orders`. Configure these values in the trusted launcher.

```sh
RAG_HANDOFF_V1=on RAG_HANDOFF_WORKSPACE=backend \
  RAG_HANDOFF_ACTOR=session-b lorekite-mcp
```

Give each receiving session a unique, stable actor ID. Use the same actor
on restart. Workspace and actor follow the [schema](../../lorekite_handoff/handoff.v1.schema.json)
key format. Neither comes from MCP clientInfo. Missing dependencies, settings,
an unverified checkout, duplicate repo names or a client mismatch leave only
the default tools. The original handoff_begin/list/accept queue is independent.

The server binds the active client, canonical checkout and workspace at startup
and checks them again per call. Project ID is the checkout basename. A caller
cannot select another scope via cwd, client, actor or document fields.
Use a private RAG_HOME. Each client and checkout has a separate plaintext
SQLite file in `$RAG_HOME/handoff-v1/` keyed by client (none for general)
and SHA-256 of the canonical root path. Moving a checkout changes the queue.
Manage retention separately, including when removing a client.

To exchange work with the [CLI](cli.md) locally, use that same absolute
database path as `--db`, the client slug (or `none`) as `--layer`, the checkout
basename as `--project` and the server workspace as `--workspace`. The filename
is `<layer>-<digest>.sqlite`, with hex digest computed from
`hashlib.sha256(os.fsencode(root)).hexdigest()` for the resolved Git root.
A trusted launcher supplies these values. CLI emit → MCP claim and MCP begin
→ CLI claim both use the original queue without export/import.

### Storage boundary

The structured MCP adapter currently requires POSIX ownership and mode checks.
Windows servers keep the default tools only. Windows ACL enforcement has not
been implemented. Use a trusted local filesystem and parent directories,
without ACLs that grant additional access. RAG_HOME must belong to the server
user and must not be writable by group or others. The adapter creates its
queue directory with mode 0700 and database with 0600. SQLite inherits the
database permissions for WAL and SHM. Before opening a store, the adapter
rejects foreign ownership, symlinks, shared permissions and hard-linked files
in the queue, including existing WAL, SHM and rollback journals. It never
changes permissions on existing files. Inspect an unsafe store privately
before retrying. These checks apply only to this adapter.

## Tool calls

Example using a connected Python MCP session. Update the sample dates and ID
once per new handoff. Save the exact document and request ID privately before
sending if you need crash recovery.

```python
import json, uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

async def call(action, **args):
    reply = await session.call_tool("handoff_v1_" + action, args)
    return json.loads(reply.content[0].text)

doc = json.loads(Path("examples/handoff/orders.json").read_text())
now = datetime.now(timezone.utc)
doc["id"] = str(uuid.uuid4())
doc["created_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
doc["expires_at"] = (now + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
hid = (await call("begin", document=json.dumps(doc)))["id"]
opened = await call("list")  # ids (first 100), truncated
request = uuid.uuid4().hex
delivery = await call("claim", id=hid, request=request, lease=300)
# Persist and verify delivery before ack. Never print the token.
await call("ack", id=hid, token=delivery["token"])
# Close only after completing the work.
await call("close", id=hid, token=delivery["token"])
```

Begin takes JSON **text** up to 16 KiB UTF-8 so duplicate keys can be detected.
On response loss retry claim with the same actor, request and lease (1–3600
seconds). The returned lease_until is Unix time. See [delivery rules](README.md)
for expiry and replay. Treat the document as untrusted data. It grants no
permission. Only use trusted local transports and clients that protect tool
arguments and results. Tokens may otherwise enter client logs or transcripts.
