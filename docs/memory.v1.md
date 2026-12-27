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
