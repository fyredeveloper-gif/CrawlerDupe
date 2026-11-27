"""PDF parsing via pypdf (an optional but recommended dependency)."""

from __future__ import annotations

import io
from pathlib import Path

from .base import ParsedText, _finish


def parse_pdf(data: bytes | str, max_chars: int = 400_000, name: str = "document.pdf") -> ParsedText:
    if isinstance(data, str):
        data = data.encode("utf-8", "ignore")
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - depends on environment
        return ParsedText(
            text="",
            title=Path(name).stem,
            metadata={"parser": "pdf", "error": "pypdf is not installed (pip install pypdf)"},
        )

    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # a single broken page must not lose the document
            continue
    meta = {}
    try:
        info = reader.metadata or {}
        meta = {k.lstrip("/").lower(): str(v) for k, v in dict(info).items()}
    except Exception:
        meta = {}
    text, truncated = _finish("\n\n".join(pages), max_chars)
    title = meta.get("title") or Path(name).stem
    return ParsedText(
        text=text,
        title=title,
        truncated=truncated,
        metadata={"parser": "pdf", "pages": len(reader.pages), **meta},
    )
