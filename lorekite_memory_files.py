"""Explicit, read-only memory.v1 lookups over a trusted file manifest."""
import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from lorekite_memory import MemoryErrorV1, parse_markdown, resolve_at

_MAX_BYTES = 32768
_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])\.", re.I)


def _check_file(info: os.stat_result, expected: os.stat_result | None = None) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 <= info.st_size <= _MAX_BYTES:
        raise MemoryErrorV1("expected a bounded regular file with one link")
    if expected is not None and (not os.path.samestat(expected, info) or info.st_size != expected.st_size):
        raise MemoryErrorV1("changed memory file")


def _read(path: Path, digest: str) -> dict:
    try:
        before = path.lstat()
        _check_file(before)
        flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with open(path, "rb", opener=lambda p, mode: os.open(p, mode | flags)) as stream:
            _check_file(os.fstat(stream.fileno()), before)
            data = stream.read(_MAX_BYTES + 1)
            _check_file(os.fstat(stream.fileno()), before)
        if len(data) != before.st_size or hashlib.sha256(data).hexdigest() != digest:
            raise MemoryErrorV1("memory digest mismatch")
        record = parse_markdown(data.decode("utf-8"))
    except (OSError, UnicodeError):
        raise MemoryErrorV1("unreadable memory file") from None
    if record is None:
        raise MemoryErrorV1("expected memory.v1")
    return record


@dataclass(frozen=True)
class FileMatch:
    record: dict
    filename: str
    sha256: str


@dataclass(frozen=True)
class MemoryFiles:
    """Caller-approved snapshot. Neither note contents nor query parameters grant access."""
    root: Path
    client: str
    scope: str
    files: tuple[tuple[str, str], ...]

    def resolve_at(self, record_id: str, *, client: str, scope: str, as_of: str) -> FileMatch | None:
        if client != self.client or scope != self.scope:
            raise MemoryErrorV1("memory partition mismatch")
        if (not isinstance(self.root, Path) or not self.root.is_absolute()
                or type(self.files) is not tuple or not 1 <= len(self.files) <= 256):
            raise MemoryErrorV1("invalid memory manifest")
        seen = set()
        for item in self.files:
            if type(item) is not tuple or len(item) != 2:
                raise MemoryErrorV1("invalid manifest entry")
            name, digest = item
            if (type(name) is not str or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}\.md", name)
                    or _DEVICE.match(name) or name.lower() in seen
                    or type(digest) is not str or not re.fullmatch("[a-f0-9]{64}", digest)):
                raise MemoryErrorV1("invalid manifest entry")
            seen.add(name.lower())

        citations = {}

        def entries():
            # resolve_at checks client, scope, ID and time before consuming this iterator.
            try:
                if self.root.resolve(strict=True) != self.root:
                    raise MemoryErrorV1("expected a canonical directory")
            except (OSError, RuntimeError):
                raise MemoryErrorV1("unavailable memory directory") from None
            for name, digest in self.files:
                record = _read(self.root / name, digest)
                if record["scope"] != scope:
                    raise MemoryErrorV1("memory partition mismatch")
                citations[record["id"]] = (name, digest)
                yield self.client, record

        hit = resolve_at(entries(), record_id, client=client, scope=scope, as_of=as_of)
        return FileMatch(hit, *citations[hit["id"]]) if hit else None
