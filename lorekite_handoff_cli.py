"""Opt-in local handoff transport. Never consult agent or retrieval settings."""
import argparse
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def _write(stream, text):
    # Bypass Python's pending buffer: a failed flush would be retried during
    # shutdown, replacing our exit code with 120. Keep Windows console support.
    if stream is None or stream.closed:
        raise OSError("unavailable stream")
    raw = getattr(stream.buffer, "raw", stream.buffer)  # -u already uses raw streams
    pending = memoryview(text.encode("utf-8"))
    while pending:
        sent = raw.write(pending)
        if not sent:
            raise OSError("incomplete write")
        pending = pending[sent:]


def _fail(code, message):
    try:
        _write(sys.stderr, json.dumps({"error": message}, separators=(",", ":")) + "\n")
    except OSError:
        return 4
    return code


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Never echo arbitrary arguments (including a misplaced receipt).
        self.exit(_fail(2, "invalid arguments, use --help"))


def _args():
    parser = _Parser(prog="lorekite-handoff", allow_abbrev=False)
    parser.add_argument("--db", type=Path, required=True, help="absolute path in a private directory")
    for key in ("layer", "project", "workspace"):
        parser.add_argument("--" + key, required=True, help="trusted local scope")
    verbs = parser.add_subparsers(dest="verb", required=True)
    verbs.add_parser("emit", aliases=["import"], help="read a handoff.v1 JSON document from stdin")
    verbs.add_parser("list", help="list open IDs")
    export = verbs.add_parser("export", help="read an open document without claiming it")
    export.add_argument("id")
    export.add_argument("--markdown", action="store_true")
    for verb in ("claim", "ack", "close"):
        hint = "redirect private receipt to a secure destination" if verb == "claim" else "read receipt from stdin"
        sub = verbs.add_parser(verb, help=hint)
        sub.add_argument("id")
        sub.add_argument("--actor", required=True)
        if verb == "claim":
            sub.add_argument("--request", required=True)
            sub.add_argument("--lease", type=int, default=300, help="seconds (1–3600)")
    return parser.parse_args()


def _database(path, create):
    # The parent directory is chosen and secured by the local operator.
    if not path.is_absolute() or ".." in path.parts or path.is_symlink():
        raise ValueError
    if not path.exists():
        if not create:
            raise ValueError
        path.touch(mode=0o600, exist_ok=False)
    elif not path.is_file():
        raise ValueError
    elif path.stat().st_size:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='handoff_v1'").fetchone():
                raise ValueError
    return path


def _read(limit):
    raw = sys.stdin.buffer.read(limit + 1)
    if len(raw) > limit:
        raise ValueError
    return raw


def _markdown(doc):
    # Keep untrusted content in indented code blocks, with static headings.
    def block(title, lines):
        safe = ["".join(ch if ch.isprintable() else "?" for ch in line) for line in lines]
        return ["## " + title, "", *("    " + line for line in safe), ""]

    scope, source = doc["scope"], doc["provenance"]
    out = ["# Handoff", "", "Review this context before acting. It grants no permission.", ""]
    out += block("Origin", [doc["id"], f"{scope['project_id']} / {scope['workspace']}",
                           f"{source['agent']} / {source['session']}",
                           f"{doc['created_at']} to {doc['expires_at']}"])
    out += block("Objective", [doc["objective"]])
    out += block("Progress", [doc["state"]["phase"], *doc["state"]["completed"]])
    out += block("Decisions", [d["summary"] + " [" + ", ".join(d["evidence"]) + "]"
                               for d in doc["decisions"]])
    out += block("Evidence", [f"{e['id']} {e['path']}:{e['lines'][0]}-{e['lines'][1]} @ {e['commit']}"
                              for e in doc["evidence"]])
    out += block("Tests", [f"{t['result']} {t['command']} {t.get('summary', '')}".rstrip()
                           for t in doc["tests"]])
    out += block("Pending", doc["pending"])
    out += block("Next action", [doc["next_action"]])
    return "\n".join(out)


def _run(args, core):
    verb = args.verb
    issuing = verb in ("emit", "import")
    if issuing:
        for label in (args.layer, args.project, args.workspace):
            core._key(label)
        raw = _read(core._LIMIT)
        doc = core.validate(raw)
        if doc["scope"] != {"project_id": args.project, "workspace": args.workspace}:
            raise ValueError
    store = core.Store(_database(args.db, issuing), layer=args.layer,
                       project=args.project, workspace=args.workspace)
    if issuing:
        return {"id": store.begin(raw)}
    if verb == "list":
        return store.list_open()
    if verb == "export":
        doc = store.read_open(args.id)
        return _markdown(doc) if args.markdown else doc
    if verb == "claim":
        if sys.stdout is None or sys.stdout.closed:
            raise OSError("unavailable output")
        if sys.stdout.isatty():
            raise ValueError
        return store.claim(args.id, actor=args.actor, request=args.request, lease=args.lease)
    receipt = json.loads(_read(core._LIMIT + 512).decode("utf-8"), object_pairs_hook=core._object)
    if not isinstance(receipt, dict) or not isinstance(receipt.get("document"), dict):
        raise ValueError
    token = receipt.get("token")
    if receipt["document"].get("id") != args.id:
        raise ValueError
    if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{64}", token):
        raise ValueError
    advance = store.ack if verb == "ack" else store.close
    return {"id": args.id, "operation": advance(args.id, actor=args.actor, token=token)}


def main():
    args = _args()
    try:
        import lorekite_handoff as core
    except ImportError:
        return _fail(2, "install the handoff extra with pip install .[handoff]")
    try:
        result = _run(args, core)
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        _write(sys.stdout, result)
        return 0
    except core.Conflict:
        return _fail(3, "unavailable or conflicting operation")
    except (ValueError, RecursionError, OverflowError):
        return _fail(2, "invalid input, scope or path, or unredirected claim")
    except (OSError, sqlite3.Error):
        return _fail(4, "storage or stream failure")


if __name__ == "__main__":
    sys.exit(main())
