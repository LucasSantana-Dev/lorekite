# RFC • memory.v1

This opt-in contract describes one compact assertion with provenance. A record
is a mapping of strings, lists and mappings. It has no filename, database row
or embedding. Moving a note preserves its ID. A change of scope requires a new
identity and an explicit review of its links.

## Markdown representation

```markdown
---
schema: memory.v1
id: atlas:packing-2
scope: atlas
type: decision
created: 2026-02-28T15:10:00Z
modified: 2026-03-01T00:00:00Z
valid_from: 2026-03-01T00:00:00Z
sources:
  - {kind: document, ref: "minutes/packing.md#second"}
relations:
  - type: supersedes
    target: atlas:packing-1
    status: verified
    evidence: "minutes/packing.md#second"
  - {type: related_to, target: atlas:packing-1, status: inferred}
---
Use reusable pouches for the sample kit.
```

## Logical schema

Keys are closed at every level. All scalar values are nonblank UTF-8 strings
without NUL. Omit absent optional fields. All byte limits count UTF-8 bytes.

| Field | Contract |
|---|---|
| schema | Literal `memory.v1` |
| scope | One opaque namespace matching `[a-z][a-z0-9_-]{0,47}` |
| id | `scope:local`, where local follows the same grammar. Unique in the collection |
| type | `fact`, `decision`, `preference`, `procedure` or `event` |
| created, modified | Record creation and last edit. Creation must precede or equal modification |
| valid_from, valid_to (optional end) | Effective interval, inclusive start and strictly later exclusive end. Omitted end means open |
| sources | 1–8 objects with `kind` (`document`, `event` or `user`) and a unique `ref` of up to 256 bytes |
| relations (optional) | 0–16 directed links, unique by (type, target) |
| body | Up to 4096 bytes of Markdown. Supplied after the closing delimiter |

Times use UTC `YYYY-MM-DDTHH:MM:SS[.ffffff]Z` with 1–6 optional fractional
digits. A recording can describe past or scheduled facts. Editing a record
never changes its effective interval implicitly.

Each link has a `type` (`supports`, `contradicts`, `related_to` or `supersedes`),
a distinct same-scope `target` ID and a `status`. A `verified` link requires
`evidence` equal to a source ref on the asserting record. An `inferred` link
has no evidence and cannot supersede. Verification is an author's assertion.
Readers must independently authorize scope and check evidence before relying
on it. Source refs are opaque locators and the parser never opens them.

A replacement points from new to old. Its start must equal the previous
record's end. Both records remain intact. This rule makes time advance along
a replacement chain and precludes cycles. A single record can have unresolved
links. Validate a closed collection before following any of them.

## Python API

```python
from lorekite_memory import parse_markdown, validate_collection, validate_record

# previous_text and current_text are strings supplied by the caller.
old = parse_markdown(previous_text)
new = parse_markdown(current_text)
validate_collection([new, old])
validate_record(new)  # also accepts records from other storage
```

Call the parser only for candidate notes. Plain text and valid unversioned
frontmatter return `None`. Malformed frontmatter and unknown schema versions
raise `MemoryErrorV1`, a `ValueError`. Use exact opening and closing `---`
lines with LF or CRLF. The closing delimiter can also end at EOF. This
leaves an empty body, valid for legacy notes and rejected for `memory.v1`.
CRLF becomes LF before byte counts. For every candidate, the header excluding
delimiters is limited to 8192 bytes and five YAML node levels. Only a declared
`memory.v1` record has its body read and checked against the 4096-byte limit.
Duplicate keys, tags, anchors, aliases and merges are rejected. Quote YAML
boolean-like and numeric strings. The validator returns its input without
mutation. Revalidate after edits.

The parser has no automatic index or migration integration. Existing readers
keep their current behavior. Run `python memory_v1_test.py` against the
[synthetic examples](../tests/fixtures/memory-v1/).

## Effective-time lookup

Use a trusted caller to select a closed collection in one authorized client
layer and scope. Pass the storage layer alongside each parsed record. Neither
note content nor a tool argument grants access. Check source evidence before
admitting a collection. The resolver checks references and never opens them.

```python
from lorekite_memory import resolve_at

# old and new are the parsed examples above, both stored in the demo layer.
hit = resolve_at([("demo", old), ("demo", new)], "atlas:packing-1",
                 client="demo", scope="atlas", as_of="2026-03-01T00:00:00Z")
assert hit["id"] == "atlas:packing-2"
assert hit["sources"][0]["ref"] == "minutes/packing.md#second"
```

Supply an explicit UTC instant, including for current queries. Any member ID
can locate the version effective at that instant. Only verified `supersedes`
links connect versions. An edit or late recording does not change validity.
This answers what applied then, using today's records. It cannot reconstruct
what was known then. Treat the returned record as read-only. Retain the input
records for history and cite the selected ID and sources.

Unknown IDs in the authorized scope and times outside a chain return `None`.
A mismatched layer or scope raises `MemoryErrorV1` before link traversal.
The explicit layer `none` selects general records only. No wildcard is used.
A malformed collection, cycle, fork or merge fails the entire lookup.
The single-result API requires linear histories even when the underlying
schema can express multiple predecessors. Work is linear in collection size.

### Future index integration

1. Opt in per source. Store the stable ID, scope, effective interval, evidence
   and chunk references in the owning layer. Keep legacy reads unchanged and
   test idempotent schema upgrades against copies of old fixture databases.
2. Validate the complete affected partition and commit records, links and
   chunks together on edits, moves and deletes. Check WAL cache invalidation.
3. Derive authorization from the process. Resolve each authorized partition
   independently before ranking and top-k selection. Include time in any
   cached selection. Test historical citations, expired-only queries and
   conflicts with identical IDs across clients before enabling search.

## Explicit file lookup

A trusted application can pin a small reviewed collection and cite the exact
file that supplied a decision. This example runs from the repository root
with the synthetic fixtures checked out as UTF-8 with LF endings.

```python
from pathlib import Path
from lorekite_memory_files import MemoryFiles

approved = MemoryFiles(
    Path("tests/fixtures/memory-v1").resolve(), client="demo", scope="atlas",
    files=(
        ("previous.md", "5653ffac6014ee6d7cdde29dbf6c487c7cb128f9babefdaf93995203246a3966"),
        ("current.md", "cf997041d6eba636b63ff320b6b01fa0ba340f2ad6728de76abceb065836b220"),
    ),
)
hit = approved.resolve_at("atlas:packing-1", client="demo", scope="atlas",
                          as_of="2026-03-01T00:00:00Z")
assert hit.filename == "current.md"
assert hit.record["sources"][0]["ref"] == "minutes/packing.md#second"
```

The host supplies the trusted manifest and the authenticated client and
scope. Never accept these from a note or an untrusted query. The host must
control the canonical absolute root and its parents, enforce file ownership
and permission modes, and coordinate concurrent writers. The adapter does
not enforce owner or mode. It checks regular file type, size, identity and
single-link status on the open descriptor before and after reading. These
checks cannot detect every transient change between observations or prevent
concurrent directory replacement.

List 1–256 direct children by unique case-insensitive ASCII basename and
lowercase SHA-256 of the **reviewed raw bytes**. A changed line ending also
changes the digest. Reapprove changes independently. Generating hashes
from the same untrusted files at lookup time defeats the integrity check.
Only regular, singly linked UTF-8 `.md` files up to 32 KiB are admitted.
No directory scan occurs. Unlisted files, including legacy notes, stay
untouched. A missing, changed, legacy or invalid listed note fails the
whole lookup with `MemoryErrorV1`.

Each lookup reads and validates the full manifest again. A match carries
the selected record, basename and digest. No effective record returns
`None`. The digest binds bytes to the manifest. The adapter neither opens
source references nor verifies the author's claims. It has no automatic
effect on indexing, ranking or agent tools.
