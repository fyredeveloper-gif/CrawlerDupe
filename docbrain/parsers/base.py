"""Parser registry and shared result type."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..utils import normalize_text


@dataclass
class ParsedText:
    text: str
    title: str = ""
    metadata: dict = field(default_factory=dict)
    truncated: bool = False


def _dispatch(suffix: str, data: bytes | str, name: str, max_chars: int) -> ParsedText:
    from .html import parse_html
    from .markdown import parse_markdown
    from .pdf import parse_pdf
    from .text import parse_text

    suffix = suffix.lower()
    if suffix in (".html", ".htm", ".xhtml"):
        return parse_html(data, max_chars=max_chars, name=name)
    if suffix in (".md", ".markdown", ".mdx"):
        return parse_markdown(data, max_chars=max_chars, name=name)
    if suffix == ".pdf":
        return parse_pdf(data, max_chars=max_chars, name=name)
    return parse_text(data, max_chars=max_chars, name=name)


def parse_bytes(data: bytes, name: str, max_chars: int = 400_000) -> ParsedText:
    return _dispatch(Path(name).suffix or ".txt", data, name, max_chars)


def parse_file(path: Path, max_chars: int = 400_000) -> ParsedText:
    parsed = _dispatch(path.suffix, path.read_bytes(), path.name, max_chars)
    if not parsed.title:
        parsed.title = path.stem.replace("-", " ").replace("_", " ").strip()
    parsed.metadata.setdefault("path", str(path))
    return parsed


def _finish(text: str, max_chars: int) -> tuple[str, bool]:
    cleaned = normalize_text(text)
    if len(cleaned) > max_chars:
        return cleaned[:max_chars], True
    return cleaned, False
