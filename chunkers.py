"""Language-aware chunkers. Each returns list[(start_line, end_line, text, symbol_name)].

Keep chunks:
- Python: top-level definitions and MCP tool dictionaries (via stdlib ast).
- TS/JS: regex on top-level `export? (async )?(function|class|const NAME =)` blocks, brace-matched.
- Shell: regex on `NAME() {` blocks plus bounded top-level regions.
- Config / others: fall back to markdown-style word-count windows.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import List, Tuple

Chunk = Tuple[int, int, str, str]  # start_line (1-idx), end_line, text, symbol

MAX_CHUNK_LINES = 250
MIN_CHUNK_CHARS = 40


def _tool_binding(node: ast.stmt) -> str | None:
    """Recognize named MCP tool dictionaries without executing the module."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
    elif isinstance(node, ast.AnnAssign):
        target = node.target
    else:
        return None
    if not isinstance(target, ast.Name) or not isinstance(node.value, ast.Dict):
        return None
    keys = {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
    return target.id if {"name", "description", "inputSchema"} <= keys else None


def chunk_python(text: str) -> List[Chunk]:
    # Match Python line numbering even inside strings containing form feeds.
    lines = re.split(r"\r\n?|\n", text)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return chunk_fallback(text)
    chunks: List[Chunk] = []
    has_definition = False
    for node in tree.body:
        start = node.lineno
        end = node.end_lineno or start
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
            body = "\n".join(lines[start - 1:end])
            if len(body) < MIN_CHUNK_CHARS:
                continue
            has_definition = True
        else:
            name = _tool_binding(node)
            if not name:
                continue
            # AST columns are UTF-8 byte offsets. Exclude adjacent statements.
            end = min(end, start + MAX_CHUNK_LINES - 1)
            parts = lines[start - 1:end]
            if end == node.end_lineno:
                parts[-1] = parts[-1].encode()[:node.end_col_offset].decode()
            parts[0] = parts[0].encode()[node.col_offset:].decode()
            body = "\n".join(parts)
            if len(body) < MIN_CHUNK_CHARS:
                continue
        chunks.append((start, end, body[:8000], name))
    # Preserve other top-level content in modules that used whole-file fallback.
    return chunks if has_definition else chunk_fallback(text)


_TS_DECL = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?:export\s+(?:default\s+)?)?"
    r"(?:async\s+)?"
    r"(?:function\*?\s+(?P<fn>[A-Za-z_$][\w$]*)"
    r"|class\s+(?P<cls>[A-Za-z_$][\w$]*)"
    r"|(?:const|let|var)\s+(?P<var>[A-Za-z_$][\w$]*)\s*[:=]"
    r"|(?:interface|type|enum)\s+(?P<ty>[A-Za-z_$][\w$]*))",
    re.MULTILINE,
)


def chunk_ts(text: str) -> List[Chunk]:
    lines = text.splitlines()
    matches = list(_TS_DECL.finditer(text))
    if not matches:
        return chunk_fallback(text)
    chunks: List[Chunk] = []
    for i, m in enumerate(matches):
        if m.group("indent"):
            continue  # only top-level declarations
        name = m.group("fn") or m.group("cls") or m.group("var") or m.group("ty") or "?"
        start_line = text.count("\n", 0, m.start()) + 1
        end_line = (
            text.count("\n", 0, matches[i + 1].start()) + 1
            if i + 1 < len(matches)
            else len(lines) + 1
        )
        end_line = min(end_line, start_line + MAX_CHUNK_LINES)
        body = "\n".join(lines[start_line - 1 : end_line - 1])
        if len(body) >= MIN_CHUNK_CHARS:
            chunks.append((start_line, end_line - 1, body[:8000], name))
    return chunks or chunk_fallback(text)


_SHELL_FN = re.compile(r"^(?P<name>[A-Za-z_][\w]*)\s*\(\)\s*\{", re.MULTILINE)


_BATS_TEST = re.compile(r"""^[ \t]*@test[ \t]+("(?:\\.|[^"\\])*"|'[^']*'|[^\s'"]+)[ \t]*\{""")


def chunk_bats(text: str) -> List[Chunk]:
    """Keep short cases and their labels even in suites with shell helpers."""
    lines = text.splitlines()
    tests: List[Chunk] = []
    for start, line in enumerate(lines, 1):
        match = _BATS_TEST.match(line)
        if not match:
            continue
        label = match[1]
        if label.startswith(("'", '"')):
            label = label[1:-1]
        # Look for a closing line, not a brace in a quoted assertion.
        end = start
        if not line.rstrip().endswith("}"):
            while end < len(lines) and not _BATS_TEST.match(lines[end]):
                end += 1
                if re.fullmatch(r"\s*}\s*(?:#.*)?", lines[end - 1]):
                    break
        tests.append((start, end, "\n".join(lines[start - 1:end])[:8000], label))
    if not tests:
        return chunk_shell(text)
    return sorted(tests + chunk_shell(text, fallback=False))


def chunk_shell(text: str, *, fallback: bool = True) -> List[Chunk]:
    lines = text.splitlines()
    matches = list(_SHELL_FN.finditer(text))
    chunks: List[Chunk] = []
    for m in matches:
        name = m.group("name")
        start = text.count("\n", 0, m.start()) + 1
        depth = 0
        i = start - 1
        end = start
        while i < len(lines):
            depth += lines[i].count("{") - lines[i].count("}")
            i += 1
            if depth <= 0 and i > start - 1:
                end = i
                break
        body = "\n".join(lines[start - 1 : end])
        if len(body) >= MIN_CHUNK_CHARS:
            chunks.append((start, end, body[:8000], name))
    if not fallback:  # Bats handles its own test regions.
        return chunks
    if not chunks:
        return chunk_fallback(text)

    # Preserve function boundaries and fill only uncovered line ranges.
    result: List[Chunk] = []
    cursor = 0
    for chunk in chunks:
        result.extend(_shell_region(lines, cursor, chunk[0] - 1))
        result.append(chunk)
        cursor = max(cursor, chunk[1])
    result.extend(_shell_region(lines, cursor, len(lines)))
    return result


def _shell_region(lines: list[str], start: int, stop: int) -> List[Chunk]:
    """Bound additional windows by lines and the indexer's character cap."""
    chunks: List[Chunk] = []
    while start < stop:
        end = start + 1
        size = len(lines[start])
        while end < stop and end - start < MAX_CHUNK_LINES and size + 1 + len(lines[end]) <= 4000:
            size += 1 + len(lines[end])
            end += 1
        body = "\n".join(lines[start:end])[:4000]
        # Even a one-line assignment or command can control the whole script.
        # Avoid tiny comment-only chunks (shebangs, section separators).
        if len(body.strip()) >= MIN_CHUNK_CHARS or any(
            line.strip() and not line.lstrip().startswith("#") for line in body.splitlines()
        ):
            chunks.append((start + 1, end, body, ""))
        start = end
    return chunks


def chunk_fallback(text: str) -> List[Chunk]:
    """Word-count window for non-code / unrecognized content."""
    lines = text.splitlines()
    if not lines:
        return []
    chunks: List[Chunk] = []
    i = 0
    while i < len(lines):
        start = i
        word_count = 0
        while i < len(lines) and word_count < 300:
            word_count += len(lines[i].split())
            i += 1
        body = "\n".join(lines[start:i]).strip()
        if body and len(body) >= MIN_CHUNK_CHARS:
            chunks.append((start + 1, i, body[:8000], ""))
        # overlap
        if i >= len(lines):
            break
        i = max(start + 1, i - 6)
    return chunks


def detect_language(path: Path) -> str:
    suf = path.suffix.lower()
    return {
        ".py": "python",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".js": "javascript",
        ".jsx": "javascript",
        ".mjs": "javascript",
        ".sh": "shell",
        ".bash": "shell",
        ".bats": "shell",
        ".zsh": "shell",
        ".md": "markdown",
        ".yml": "yaml",
        ".yaml": "yaml",
        ".json": "json",
        ".toml": "toml",
        ".rules": "text",
    }.get(suf, "text")


def chunk_file(path: Path, text: str) -> List[Chunk]:
    lang = detect_language(path)
    if lang == "python":
        return chunk_python(text)
    if lang in ("typescript", "javascript"):
        return chunk_ts(text)
    if path.suffix.lower() == ".bats":
        return chunk_bats(text)
    if lang == "shell":
        return chunk_shell(text)
    return chunk_fallback(text)
