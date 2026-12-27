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
    target: boreal:packing-1
    status: verified
    evidence: "minutes/packing.md#second"
  - {type: related_to, target: boreal:packing-1, status: inferred}
---
Use reusable pouches for the sample kit.
