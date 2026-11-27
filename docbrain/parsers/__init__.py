"""Document parsers: turn bytes on disk into clean text."""

from .base import ParsedText, parse_bytes, parse_file
from .html import parse_html
from .markdown import parse_markdown
from .pdf import parse_pdf
from .text import parse_text

__all__ = [
    "ParsedText",
    "parse_bytes",
    "parse_file",
    "parse_html",
    "parse_markdown",
    "parse_pdf",
    "parse_text",
]
