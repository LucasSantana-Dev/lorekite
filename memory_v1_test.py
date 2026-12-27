"""Offline contract tests. All notes are synthetic."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from lorekite_memory import MemoryErrorV1, parse_markdown, validate_collection, validate_record

FIXTURES = Path(__file__).parent / "tests/fixtures/memory-v1"


def note(name):
    return (FIXTURES / f"{name}.md").read_text(encoding="utf-8")


class MemoryContract(TestCase):
    def test_move_and_storage_independence(self):
        with TemporaryDirectory() as tmp:
            first = Path(tmp) / "one.md"
            first.write_text(note("current"), encoding="utf-8")
            record = parse_markdown(first.read_text(encoding="utf-8"))
            moved = first.rename(first.with_name("two.md"))
            self.assertEqual(record, parse_markdown(moved.read_text(encoding="utf-8")))
        self.assertEqual(record["id"], "atlas:packing-2")
        self.assertEqual(record, validate_record(record))
        self.assertTrue(record["body"].startswith("Use reusable"))
        self.assertEqual(record, parse_markdown(note("current").replace("\n", "\r\n")))

    def test_legacy_and_versions(self):
        for text in ("plain note", note("legacy")):
            self.assertIsNone(parse_markdown(text))
        self.reject("memory.v1", "memory.v2")
        self.reject("schema: memory.v1", "schema: 1")

    def test_legacy_body_and_eof(self):
        for newline in ("\n", "\r\n"):
            header = newline.join(["---", "title: old", "---"])
            for suffix in ("", newline + "a" * 25000, newline + "schema: memory.v2"):
                with self.subTest(newline=newline, size=len(suffix)):
                    self.assertIsNone(parse_markdown(header + suffix))
            with self.assertRaises(MemoryErrorV1):
                parse_markdown(header + "suffix")

    def test_version_before_body_limit(self):
        header = note("current").split("\n---\n")[0] + "\n---"
        for suffix in ("", "\n" + "a" * 25000, "\n" + "é" * 2049):
            with self.assertRaisesRegex(MemoryErrorV1, "body"):
                parse_markdown(header + suffix)
        for suffix in ("", "\n" + "a" * 25000):
            with self.assertRaisesRegex(MemoryErrorV1, "schema"):
                parse_markdown(header.replace("memory.v1", "memory.v2") + suffix)
        self.assertEqual(parse_markdown(header + "\r\n" + "a\r\n" * 2048)["body"], "a\n" * 2048)

    def reject(self, old, new):
        self.assertIn(old, note("current"))
        with self.assertRaises(MemoryErrorV1, msg=new[:60]):
            parse_markdown(note("current").replace(old, new, 1))

    def test_malformed(self):
        for value in ["id: another", "extra: 1", "42: true", "scope: atlas",
                      "bad: [", "bad: !!python/object:builtins.object {}",
                      "bad: &loop [*loop]", "<<: {scope: atlas}", "bad: " + "[" * 800]:
            with self.subTest(value=value[:24]):
                self.reject("schema: memory.v1", "schema: memory.v1\n" + value)
        self.reject("kind: document", "kind: document, kind: event")
        self.reject("type: decision", "type: [decision]")
        self.reject("ref: \"minutes/packing.md#second\"", "ref: false")
        self.reject("type: decision", "type: unknown")
        self.reject("scope: atlas", "scope: null")
        self.reject("\n---\nUse", "\nUse")
        self.reject("Use reusable pouches for the sample kit.", " ")

    def test_temporal(self):
        self.reject("2026-02-28T15:10:00Z", "2026-03-03T00:00:00Z")
        self.reject("2026-02-28T15:10:00Z", "2026-02-30T00:00:00Z")
        self.reject("2026-02-28T15:10:00Z", "2026-02-28")
        self.reject("valid_from:", "valid_to: 2026-03-01T00:00:00Z\nvalid_from:")
        self.reject("valid_from:", "valid_to: 2025-03-01T00:00:00Z\nvalid_from:")

    def test_provenance_and_scope(self):
        with self.assertRaisesRegex(MemoryErrorV1, "scope"):
            parse_markdown(note("cross-scope"))
        self.reject("status: verified", "status: inferred")
        self.reject("status: inferred", "status: verified")
        self.reject("supersedes", "untyped")
        self.reject('evidence: "minutes/packing.md#second"', 'evidence: "unknown"')
        self.reject("target: atlas:packing-1", "target: atlas:packing-2")
        self.reject("id: atlas:", "id: other:")

    def test_supported_boundaries(self):
        record = parse_markdown(note("current"))
        record["body"] = "é" * 2048
        record["modified"] = "2026-03-01T00:00:00.1Z"
        record["sources"] += [{"kind": "user", "ref": str(i)} for i in range(7)]
        record["relations"] += [
            {"type": "supports", "target": f"atlas:p{i}", "status": "inferred"}
            for i in range(14)
        ]
        validate_record(record)
        for key, extra in [("sources", {"kind": "event", "ref": "extra"}),
                           ("relations", {"type": "supports", "target": "atlas:extra",
                                          "status": "inferred"})]:
            with self.assertRaises(MemoryErrorV1):
                validate_record({**record, key: record[key] + [extra]})

    def test_closed_keys_and_yaml_safety(self):
        self.reject("kind: document", "kind: document, author: test")
        self.reject("target: atlas:packing-1", "target: atlas:packing-1, target: atlas:other")
        self.reject("status: inferred", "status: inferred, weight: 1")
        self.reject("type: decision", "type: !!str decision")
        self.reject("type: decision", "type: &type decision")
        self.reject("type: decision", "type: *missing")
        self.reject("created:", "body: hidden\ncreated:")
        self.reject("scope: atlas", "scope: atlas\n<<: {scope: elsewhere}")
        self.reject("scope: atlas", "scope: atlas\n---\nschema: memory.v1")
        with self.assertRaises(MemoryErrorV1):
            parse_markdown("---\n[1, 2]\n---\ntext")

    def test_collection(self):
        old, new = map(parse_markdown, (note("previous"), note("current")))
        validate_collection([new, old])
        for records in [[new], [old, old], [new, dict(old, valid_to="2026-03-02T00:00:00Z")]]:
            with self.assertRaises(MemoryErrorV1):
                validate_collection(records)

    def test_bounds_and_duplicates(self):
        record = parse_markdown(note("current"))
        for fields in [dict(body="é" * 2049), dict(sources=[]),
                       dict(sources=record["sources"] * 2),
                       dict(relations=record["relations"] * 2),
                       dict(relations=None), dict(body=1), dict(extra=None)]:
            with self.assertRaises(MemoryErrorV1):
                validate_record({**record, **fields})
        self.reject("schema:", "#" * 8192 + "\nschema:")


if __name__ == "__main__":
    main()
