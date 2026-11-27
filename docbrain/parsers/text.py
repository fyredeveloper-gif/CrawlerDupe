"""Plain-text parsing with tolerant decoding."""

from __future__ import annotations

from .base import ParsedText, _finish


def parse_text(data: bytes | str, max_chars: int = 400_000, name: str = "document.txt") -> ParsedText:
    if isinstance(data, bytes):
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                text = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:  # pragma: no cover - latin-1 never fails
            text = data.decode("utf-8", errors="replace")
    else:
        text = data
    cleaned, truncated = _finish(text, max_chars)
    return ParsedText(text=cleaned, truncated=truncated, metadata={"parser": "text"})
