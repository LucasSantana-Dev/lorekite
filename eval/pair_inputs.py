"""Git snapshots and isolated inputs adapted from sqlrecall PR #15 (23f1a4e)."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tarfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ("mrr", "hit@1", "hit@3", "hit@5")


def resolve_revision(repo: Path, ref: str) -> str:
    """Resolve a local revision once; no network, no moving ref mid-run."""
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        text=True,
    ).strip()


def snapshot(repo: Path, sha: str, dest: Path) -> None:
    """Materialize tracked files only; fail on links/special archive entries."""
    dest.mkdir(parents=True)
    raw = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=tar", sha])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for member in archive:
            path = dest / member.name
            if not path.resolve().is_relative_to(dest.resolve()):
                raise ValueError(f"unsafe archive path: {member.name}")
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"missing archive file: {member.name}")
                with source, path.open("xb") as output:
                    shutil.copyfileobj(source, output)
            else:
                raise ValueError(f"unsupported archive entry: {member.name}")


def isolated_env(job: Path, corpus: Path, model: str, cache: Path) -> dict[str, str]:
    home = job / "home"
    rag = job / "rag"
    home.mkdir(parents=True)
    rag.mkdir()
    source = rag / "sources.yaml"
    # JSON is valid YAML, including on systems with special characters in paths.
    source.write_text(json.dumps({"repos": [str(corpus)], "sources": [], "clients": {}}), encoding="utf-8")
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP") if key in os.environ}
    env.update(
        HOME=str(home), USERPROFILE=str(home), XDG_CACHE_HOME=str(home / ".cache"),
        XDG_CONFIG_HOME=str(home / ".config"),
        RAG_HOME=str(rag), RAG_DB=str(rag / "index.sqlite"), RAG_SOURCES=str(source),
        RAG_MODEL=model, RAG_CLIENT="none",
        HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def compare(before: dict, after: dict) -> dict:
    key = lambda case: (case["query"], case["expect"], case["scope"])
    if [key(c) for c in before["per_case"]] != [key(c) for c in after["per_case"]]:
        raise ValueError("evaluation case sets differ; comparison is invalid")
    if before["n"] != after["n"] or before["n"] != len(before["per_case"]) or before["n"] == 0:
        raise ValueError("evaluation case counts differ or are empty; comparison is invalid")
    changed = [
        {"query": a["query"], "scope": a["scope"], "before_rank": a["hit_rank"], "after_rank": b["hit_rank"],
         "before_hit": a["top_hit"], "after_hit": b["top_hit"]}
        for a, b in zip(before["per_case"], after["per_case"]) if a != b
    ]
    return {
        "delta": {metric: round(after[metric] - before[metric], 3) for metric in METRICS},
        "changed_cases": changed,
    }


def dependency_versions() -> dict:
    packages = ("sentence-transformers", "transformers", "torch", "numpy", "rank-bm25", "PyYAML")
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions
