"""Opt-in memory.v1 records. No filesystem, configuration or index access."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Iterable

import yaml


class MemoryErrorV1(ValueError):
    """A declared record or its representation violates memory.v1."""


class _Loader(yaml.SafeLoader):
    # Preserve ISO timestamps as strings, including fractions, across Python versions.
    yaml_implicit_resolvers = {
        k: [rule for rule in rules if rule[0] != "tag:yaml.org,2002:timestamp"]
        for k, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    depth = 0

    def compose_node(self, parent, index):
        event = self.peek_event()
        if self.depth >= 5 or event.anchor is not None or event.tag is not None:
            raise MemoryErrorV1("unsupported YAML depth, anchor, alias or tag")
        self.depth += 1
        node = super().compose_node(parent, index)
        self.depth -= 1
        return node

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=True)
            if type(key) is not str or key in result:
                raise MemoryErrorV1("invalid or duplicate key")
            result[key] = self.construct_object(value_node, deep=True)
        return result


def _text(value, field, limit):
    if type(value) is str and len(value) <= limit and value.strip() and "\0" not in value:
        try:
            if len(value.encode("utf-8")) <= limit:
                return value
        except UnicodeError:
            pass
    raise MemoryErrorV1(f"invalid or oversized {field}")


def _keys(obj, required, optional=()):
    if type(obj) is not dict or not required <= obj.keys() <= required.union(optional):
        raise MemoryErrorV1("missing or unknown field")


def _time(record, field):
    value = _text(record[field], field, 27)
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z", value):
        try:
            fmt = "%Y-%m-%dT%H:%M:%S" + (".%f" if "." in value else "") + "Z"
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise MemoryErrorV1(f"invalid UTC timestamp in {field}")


_SLUG = r"[a-z][a-z0-9_-]{0,47}"


def _scoped(value, scope):
    if not re.fullmatch(scope + ":" + _SLUG, _text(value, "id", 97)):
        raise MemoryErrorV1("invalid id or scope mismatch")


def validate_record(record: dict) -> dict:
    """Validate a logical record and return it unchanged. Links can be unresolved."""
    _keys(record, {"schema", "id", "scope", "type", "created", "modified",
                   "valid_from", "sources", "body"}, {"valid_to", "relations"})
    if record["schema"] != "memory.v1":
        raise MemoryErrorV1("unsupported schema")
    if record["type"] not in ("fact", "decision", "preference", "procedure", "event"):
        raise MemoryErrorV1("invalid type")
    scope = _text(record["scope"], "scope", 48)
    if not re.fullmatch(_SLUG, scope):
        raise MemoryErrorV1("invalid scope")
    _scoped(record["id"], scope)
    _text(record["body"], "body", 4096)
    if _time(record, "created") > _time(record, "modified"):
        raise MemoryErrorV1("modified before created")
    start = _time(record, "valid_from")
    if "valid_to" in record and _time(record, "valid_to") <= start:
        raise MemoryErrorV1("empty or reversed validity")

    sources = record["sources"]
    if type(sources) is not list or not 1 <= len(sources) <= 8:
        raise MemoryErrorV1("expected 1..8 sources")
    refs = set()
    for source in sources:
        _keys(source, {"kind", "ref"})
        ref = _text(source["ref"], "ref", 256)
        if source["kind"] not in ("document", "event", "user") or ref in refs:
            raise MemoryErrorV1("invalid or duplicate source")
        refs.add(ref)

    links = record.get("relations", [])
    if type(links) is not list or len(links) > 16:
        raise MemoryErrorV1("expected 0..16 relations")
    seen = set()
    for link in links:
        _keys(link, {"type", "target", "status"}, {"evidence"})
        kind, target = link["type"], link["target"]
        _scoped(target, scope)
        if kind not in ("related_to", "supports", "contradicts", "supersedes"):
            raise MemoryErrorV1("invalid relation type")
        if target == record["id"] or (kind, target) in seen:
            raise MemoryErrorV1("self or duplicate relation")
        seen.add((kind, target))
        if link["status"] == "verified":
            if _text(link.get("evidence"), "evidence", 256) not in refs:
                raise MemoryErrorV1("evidence must reference a source")
        elif link["status"] != "inferred" or kind == "supersedes" or "evidence" in link:
            raise MemoryErrorV1("invalid inference or relation status")
    return record


def validate_collection(records: Iterable[dict]) -> None:
    """Check a closed set, including forward references and replacement boundaries."""
    by_id = {}
    for record in records:
        validate_record(record)
        if record["id"] in by_id:
            raise MemoryErrorV1("duplicate id")
        by_id[record["id"]] = record
    for record in by_id.values():
        for link in record.get("relations", []):
            target = by_id.get(link["target"])
            if target is None:
                raise MemoryErrorV1("missing target")
            if link["type"] == "supersedes":
                if "valid_to" not in target or _time(target, "valid_to") != _time(record, "valid_from"):
                    raise MemoryErrorV1("replacement must start at previous expiry")


def parse_markdown(text: str) -> dict | None:
    """Parse a candidate note. Plain Markdown or unversioned metadata returns None."""
    if type(text) is not str:
        raise MemoryErrorV1("expected Markdown text")
    if not text.startswith(("---\n", "---\r\n")):
        return None
    # Each normalized LF may consume two input characters. Bound the scan
    # without slicing the body or treating the scan boundary as EOF.
    match = re.match(r"---\r?\n(.{0,16384}?)\r?\n---(?:\r?\n|\Z)", text, re.DOTALL)
    if not match:
        raise MemoryErrorV1("oversized frontmatter or missing closing delimiter")
    header = match[1].replace("\r\n", "\n")
    _text(header, "frontmatter", 8192)
    try:
        fields = yaml.load(header, Loader=_Loader)
    except MemoryErrorV1:
        raise
    except (yaml.YAMLError, ValueError, OverflowError) as exc:
        raise MemoryErrorV1("invalid YAML frontmatter") from exc
    if type(fields) is not dict:
        raise MemoryErrorV1("expected frontmatter mapping")
    if "schema" not in fields:
        return None
    if fields["schema"] != "memory.v1":
        raise MemoryErrorV1("unsupported schema")
    if "body" in fields:
        raise MemoryErrorV1("body belongs after frontmatter")
    if len(text) - match.end() > 2 * 4096:
        raise MemoryErrorV1("oversized body")
    body = text[match.end():].replace("\r\n", "\n")
    return validate_record(dict(fields, body=body))


def resolve_at(entries: Iterable[tuple[str, dict]], record_id: str, *,
               client: str, scope: str, as_of: str) -> dict | None:
    """Select the effective record in a closed linear history from any member ID.

    The trusted caller supplies the authorized partition and each record's
    storage layer. Return the original record, including its source citations.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", _text(client, "client", 64)):
        raise MemoryErrorV1("invalid client")
    if not re.fullmatch(_SLUG, _text(scope, "scope", 48)):
        raise MemoryErrorV1("invalid scope")
    _scoped(record_id, scope)
    instant = _time({"as_of": as_of}, "as_of")

    records = []
    for entry in list(entries):
        if type(entry) is not tuple or len(entry) != 2:
            raise MemoryErrorV1("expected a (client, record) pair")
        layer, record = entry
        if (type(layer) is not str or layer != client
                or type(record) is not dict or record.get("scope") != scope):
            raise MemoryErrorV1("memory partition mismatch")
        records.append(record)
    validate_collection(records)

    # Every verified edge joins adjacent, positive-length intervals. Time
    # advances strictly along successor links, so cycles cannot validate.
    by_id = {record["id"]: record for record in records}
    previous, following = {}, {}
    for record in records:
        for link in record.get("relations", []):
            if link["type"] != "supersedes":
                continue
            old, new = link["target"], record["id"]
            if old in following or new in previous:
                raise MemoryErrorV1("ambiguous replacement history")
            following[old] = new
            previous[new] = old

    key = record_id
    while key in by_id:
        record = by_id[key]
        if instant < _time(record, "valid_from"):
            key = previous.get(key)
        elif "valid_to" in record and instant >= _time(record, "valid_to"):
            key = following.get(key)
        else:
            return record
    return None
