"""Markdown parsing: frontmatter, wiki-links, headings, code fences."""

from __future__ import annotations

import re
from typing import Any

from .base import ParsedText, _finish

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", re.S)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.S)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_WIKILINK_RE = re.compile(r"!?\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|([^\]]+))?\]\]")
_MDLINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)]+)\)")
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_|~~|`)")
_TASK_RE = re.compile(r"^\s*[-*]\s+\[[ xX]\]\s+", re.M)


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Minimal YAML subset: `key: value`, `key: [a, b]`, indented `- item` lists."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    block = match.group(1)
    data: dict[str, Any] = {}
    current_key: str | None = None
    list_buffer: list[str] = []

    def flush() -> None:
        nonlocal current_key, list_buffer
        if current_key and list_buffer:
            data[current_key] = list_buffer
        current_key, list_buffer = None, []

    for raw_line in block.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line.lstrip().startswith("- ") and current_key:
            list_buffer.append(_unquote(raw_line.lstrip()[2:].strip()))
            continue
        flush()
        if ":" not in raw_line:
            continue
        key, _, value = raw_line.partition(":")
        key, value = key.strip().lower(), value.strip()
        current_key = key
        if not value:
            list_buffer = []
        elif value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            data[key] = [_unquote(v.strip()) for v in inner.split(",") if v.strip()] if inner else []
            current_key = None
        else:
            data[key] = _unquote(value)
            current_key = None
    flush()
    return data, text[match.end():]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def markdown_to_text(md: str) -> str:
    text = _HTML_COMMENT_RE.sub("", md)
    text = _CODE_FENCE_RE.sub("", text)
    text = _WIKILINK_RE.sub(lambda m: m.group(2) or m.group(1), text)
    text = _MDLINK_RE.sub(lambda m: m.group(1) or "", text)
    text = _TASK_RE.sub("- ", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*+]\s+", "• ", text, flags=re.M)
    text = _EMPHASIS_RE.sub("", text)
    text = re.sub(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$", "", text, flags=re.M)
    text = text.replace(" | ", " | ")
    return text


def parse_markdown(data: bytes | str, max_chars: int = 400_000, name: str = "note.md") -> ParsedText:
    md = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    frontmatter, body = split_frontmatter(md)
    title = str(frontmatter.get("title") or "").strip()
    if not title:
        heading = re.search(r"^\s{0,3}#\s+(.+)$", body, re.M)
        title = heading.group(1).strip() if heading else ""
    text, truncated = _finish(markdown_to_text(body), max_chars)
    return ParsedText(
        text=text,
        title=title,
        truncated=truncated,
        metadata={"parser": "markdown", "frontmatter": frontmatter, "raw_markdown": body},
    )
