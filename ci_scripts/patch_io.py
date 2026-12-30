"""Shared strict text-replacement helpers for v5 patch applicators."""

from pathlib import Path


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8", newline="\n")


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected 1 match, found {count}")
    return text.replace(old, new, 1)


def replace_all(text: str, old: str, new: str, label: str, min_count: int = 1) -> str:
    count = text.count(old)
    if count < min_count:
        raise RuntimeError(f"[{label}] expected >= {min_count} matches, found {count}")
    return text.replace(old, new)


def patch_file(path: Path, fn) -> None:
    original = read_text(path)
    updated = fn(original)
    if updated == original:
        raise RuntimeError(f"[{path}] no changes applied")
    write_text(path, updated)
    print(f"Patched {path}")
