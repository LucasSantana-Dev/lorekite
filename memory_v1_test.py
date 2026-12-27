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


class EffectiveTime(TestCase):
    def setUp(self):
        self.old, self.new = [parse_markdown(note(n)) for n in ("previous", "current")]
        self.rows = [("alpha", self.new), ("alpha", self.old)]
        self.at = "2026-03-01T00:00:00Z"

    def resolve(self, rows, key="atlas:packing-1", **options):
        from lorekite_memory import resolve_at
        args = dict(client="alpha", scope="atlas", as_of=self.at)
        return resolve_at(rows, key, **{**args, **options})

    def test_frozen_timeline(self):
        import json
        cases = json.loads((FIXTURES / "timeline.json").read_text(encoding="utf-8"))
        for key, instant, ref in cases:
            for rows in (self.rows, reversed(self.rows)):
                with self.subTest(key=key, instant=instant):
                    hit = self.resolve(rows, key, as_of=instant)
                    if ref is None:
                        self.assertIsNone(hit)
                    else:
                        self.assertEqual(hit["sources"][0]["ref"], ref)
                        self.assertIn(hit, [self.new, self.old])
        self.assertEqual(self.resolve(self.rows)["id"], self.new["id"])
        self.assertIsNone(self.resolve(self.rows[1:]))

    def test_isolation_before_traversal(self):
        for options in (dict(client=None), dict(client="none"), dict(client="beta"),
                        dict(scope=".*"), dict(scope="other"), dict(as_of="today")):
            with self.assertRaises(MemoryErrorV1):
                self.resolve(self.rows, **options)
        for rows in ([("beta", self.new), ("alpha", self.old)],
                     self.rows + [("alpha", dict(self.old, scope="other", id="other:item"))]):
            with self.assertRaises(MemoryErrorV1):
                self.resolve(rows)
        with self.assertRaises(MemoryErrorV1):
            self.resolve(self.rows, "other:item")

    def test_reject_conflicts_cycles_and_inferred_replacements(self):
        edge = self.new["relations"][0]
        cycle = dict(self.old, relations=[dict(edge, target=self.new["id"],
                                                evidence=self.old["sources"][0]["ref"])])
        inferred = dict(self.new, relations=[dict(type="supersedes", status="inferred",
                                                  target=self.old["id"])])
        for rows in ([self.old, self.new, dict(self.new, body="different")],
                     [self.old, self.new, dict(self.new, id="atlas:rival")],
                     [cycle, self.new], [self.old, inferred], [self.new]):
            with self.assertRaises(MemoryErrorV1):
                self.resolve([("alpha", row) for row in rows])

    def test_ambiguous_history_and_missing_evidence(self):
        edge = self.new["relations"][0]
        second = dict(self.old, id="atlas:other")
        merge = dict(self.new, relations=[edge, dict(edge, target=second["id"])])
        missing = dict(self.new, relations=[dict(edge, evidence="absent")])
        for records in ([self.old, second, merge], [self.old, missing]):
            with self.assertRaises(MemoryErrorV1):
                self.resolve([("alpha", row) for row in records])
        with self.assertRaises(MemoryErrorV1):
            self.resolve([self.old])

    def test_holdout_scheduled_procedure(self):
        def step(name, start, end=None, previous=None):
            record = dict(self.new, type="procedure", scope="iris", id="iris:" + name,
                          valid_from=start, body=name, sources=[dict(kind="event", ref=name)],
                          relations=[])
            if end:
                record["valid_to"] = end
            if previous:
                record["relations"].append(dict(type="supersedes", target="iris:" + previous,
                                                status="verified", evidence=name))
            return ("alpha", record)

        a, b, c, d = [f"2031-08-09T10:11:12.{i}Z" for i in range(1, 5)]
        side = step("parallel", a)
        side[1]["relations"] = [dict(type="related_to", target="iris:pause", status="inferred")]
        rows = [step("pause", b, c, "start"), side, step("stop", c, d, "pause"), step("start", a, b)]
        for when, expected in ((a, "start"), (b, "pause"), (c, "stop"), (d, None)):
            for seed in ("iris:start", "iris:pause", "iris:stop"):
                hit = self.resolve(rows, seed, scope="iris", as_of=when)
                self.assertEqual(hit and hit["body"], expected)


class MemoryFilesTest(TestCase):
    def setUp(self):
        from lorekite_memory_files import MemoryFiles
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for name in ("current", "previous", "legacy", "cross-scope"):
            (self.root / (name + ".md")).write_bytes(note(name).encode("utf-8"))
        self.files = MemoryFiles(self.root, client="demo", scope="atlas", files=(
            ("previous.md", "5653ffac6014ee6d7cdde29dbf6c487c7cb128f9babefdaf93995203246a3966"),
            ("current.md", "cf997041d6eba636b63ff320b6b01fa0ba340f2ad6728de76abceb065836b220"),
        ))

    def lookup(self, files, key="atlas:packing-1", **changes):
        options = dict(client="demo", scope="atlas", as_of="2026-03-01T00:00:00Z")
        return files.resolve_at(key, **{**options, **changes})

    def test_cited_history(self):
        hit = self.lookup(self.files)
        self.assertEqual((hit.filename, hit.sha256), self.files.files[1])
        self.assertEqual(hit.record, parse_markdown(note("current")))
        hit.record["sources"].clear()
        self.assertEqual(self.lookup(self.files).record["sources"][0]["ref"], "minutes/packing.md#second")
        old = self.lookup(self.files, "atlas:packing-2", as_of="2026-02-28T00:00:00Z")
        self.assertEqual(old.filename, "previous.md")
        self.assertIsNone(self.lookup(self.files, "atlas:absent"))

    def test_deny_before_file_access(self):
        from unittest.mock import patch
        with patch("lorekite_memory_files._read", side_effect=AssertionError):
            for changes in [dict(client="other"), dict(scope="other"), dict(key="elsewhere:key"),
                            dict(as_of="now")]:
                with self.assertRaises(MemoryErrorV1):
                    self.lookup(self.files, **changes)

    def test_closed_manifest(self):
        from dataclasses import replace
        from hashlib import sha256
        for other in ("legacy", "cross-scope", "previous"):
            digest = sha256((self.root / (other + ".md")).read_bytes()).hexdigest()
            with self.assertRaises(MemoryErrorV1):
                self.lookup(replace(self.files, files=self.files.files + ((other + ".md", digest),)))
        for name in ("../current.md", "/current.md", "C:\\current.md", "nul.md", "x.md:stream", "absent.md"):
            with self.assertRaises(MemoryErrorV1):
                self.lookup(replace(self.files, files=((name, "0" * 64),)))
        with self.assertRaises(MemoryErrorV1):
            self.lookup(replace(self.files, files=self.files.files[1:]))

    def test_hardlink_race(self):
        from contextlib import contextmanager
        from unittest.mock import patch

        path = self.root / "previous.md"
        alias = self.root / "alias.md"
        original = path.read_bytes()
        for phase in ("before_open", "during_read"):
            with self.subTest(phase=phase):
                reads = []

                @contextmanager
                def racing_open(name, *args, **kwargs):
                    if name != path:
                        with open(name, *args, **kwargs) as other:
                            yield other
                        return
                    if phase == "before_open":
                        alias.hardlink_to(path)
                    with open(name, *args, **kwargs) as stream:
                        read = stream.read

                        def racing_read(size):
                            reads.append(size)
                            data = read(size)
                            if phase == "during_read":
                                alias.hardlink_to(path)
                            return data

                        with patch.object(stream, "read", racing_read):
                            yield stream

                try:
                    with patch("lorekite_memory_files.open", racing_open):
                        with self.assertRaises(MemoryErrorV1):
                            self.lookup(self.files)
                    self.assertEqual(path.stat().st_nlink, 2)
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual(len(reads), int(phase == "during_read"))
                finally:
                    alias.unlink(missing_ok=True)

    def test_changed_or_redirected_file(self):
        from dataclasses import replace
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            files = replace(self.files, root=root)
            for name, _ in files.files:
                (root / name).write_bytes((self.root / name).read_bytes())
            self.assertEqual(self.lookup(files).filename, "current.md")
            path = root / "previous.md"
            for contents in (path.read_bytes() + b"changed", b"x" * 32769):
                path.write_bytes(contents)
                with self.assertRaises(MemoryErrorV1):
                    self.lookup(files)
            path.unlink()
            try:
                path.symlink_to(self.root / "previous.md")
            except OSError as exc:
                self.skipTest(f"symlink unavailable: {exc}")
            with self.assertRaises(MemoryErrorV1):
                self.lookup(files)


if __name__ == "__main__":
    main()
