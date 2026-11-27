"""Small, dependency-free helpers shared across docbrain."""

from __future__ import annotations

import hashlib
import html
import os
import re
import tempfile
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

_WS_RE = re.compile(r"[ \t\u00a0\u2007\u202f]+")
# Split after . ! ? (optionally followed by a closing quote/bracket), but only
# when the next token looks like the start of a sentence.
_SENT_SPLIT_RE = re.compile(
    r"(?:(?<=[.!?])\s+|(?<=[.!?][\"'”’)\]])\s+)(?=[A-Z0-9\"“'(\[])"
)
_PAGE_NO_RE = re.compile(r"^\s*(?:page\s+)?\d{1,3}\s*(?:of\s+\d{1,3})?\s*$", re.I)
_TOC_RE = re.compile(r"^(?:table of contents|index)\s*$", re.I)

LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited",
    "plc", "llc", "lp", "llp", "sa", "nv", "ag", "se", "gmbh", "holdings", "holding",
}

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "inc", "corp", "co", "ltd", "llc", "plc", "st",
    "no", "vs", "etc", "eg", "ie", "fig", "approx", "jan", "feb", "mar", "apr", "jun",
    "jul", "aug", "sep", "sept", "oct", "nov", "dec", "u.s", "u.k", "e.g", "i.e",
}


def slugify(text: str, max_len: int = 80) -> str:
    """Filesystem- and Obsidian-safe slug."""
    text = unicodedata.normalize("NFKD", str(text))
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    if len(text) > max_len:
        text = text[:max_len].rstrip("-")
    return text or "untitled"


def name_key(name: str) -> str:
    """Normalize an entity name for de-duplication (strips legal suffixes, 'the')."""
    text = unicodedata.normalize("NFKD", str(name))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^\w\s&+-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if words and words[0] == "the":
        words = words[1:]
    while len(words) > 1 and words[-1] in LEGAL_SUFFIXES:
        words = words[:-1]
    return " ".join(words).strip() or text


def doc_id_for(source: str, external_id: str) -> str:
    raw = f"{source}::{external_id}".encode("utf-8", "ignore")
    return hashlib.sha1(raw).hexdigest()[:16]


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


def normalize_text(text: str) -> str:
    """Clean extracted text while keeping paragraph breaks for chunking."""
    if not text:
        return ""
    text = html.unescape(text)
    text = (
        text.replace("\r\n", "\n").replace("\r", "\n")
        .replace("\ufb01", "fi").replace("\ufb02", "fl")
        .replace("\u2018", "'").replace("\u2019", "'")
        .replace("\u201c", '"').replace("\u201d", '"')
        .replace("\u2013", "-").replace("\u2014", " - ")
        .replace("\u00ad", "")
    )
    # Join words split across line breaks by PDF layout: "acquisi-\ntion".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Blank lines delimit paragraphs; single newlines are just layout. Keeping
    # this structure matters: it stops headings from gluing onto body sentences
    # and gives the chunker paragraph boundaries to work with.
    paragraphs = re.split(r"\n[ \t]*\n", text)
    cleaned: list[str] = []
    for paragraph in paragraphs:
        lines = []
        for line in paragraph.split("\n"):
            line = _WS_RE.sub(" ", line).strip()
            if not line or _PAGE_NO_RE.match(line) or _TOC_RE.match(line):
                continue
            lines.append(line)
        if lines:
            cleaned.append(" ".join(lines))
    return "\n\n".join(cleaned).strip()


def split_sentences(text: str) -> list[str]:
    """Sentence split that survives common abbreviations and decimals."""
    if not text:
        return []
    out: list[str] = []
    for chunk in _SENT_SPLIT_RE.split(text):
        chunk = chunk.strip()
        if not chunk:
            continue
        # Re-merge fragments that were split after an abbreviation.
        if out and out[-1].lower().rsplit(" ", 1)[-1].strip(".,") in ABBREVIATIONS:
            out[-1] = f"{out[-1]} {chunk}"
        else:
            out.append(chunk)
    return out


def first_sentences(text: str, max_chars: int = 700) -> str:
    out = ""
    for sentence in split_sentences(text):
        if len(out) + len(sentence) + 1 > max_chars and out:
            break
        out = f"{out} {sentence}".strip()
    return out


def truncate(text: str, limit: int, suffix: str = "…") -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


def parse_date(value: str | None) -> str | None:
    """Best-effort ISO date (YYYY-MM-DD) from many common formats."""
    if not value:
        return None
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d")
    raw = str(value).strip()
    if not raw:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return raw
    if re.fullmatch(r"\d{8}", raw):
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})[T ]", raw)
    if m:
        return m.group(0)[:10]
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", raw)
    if m:
        month, day, year = (int(p) for p in m.groups())
        return f"{year:04d}-{month:02d}-{day:02d}"
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%Y/%m/%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(raw[: len(fmt) + 6], fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_write(path: Path, text: str) -> None:
    """Write atomically so an interrupted run never leaves half a note."""
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def safe_filename(name: str, max_len: int = 90) -> str:
    """Keep titles readable in Obsidian but strip illegal filename characters."""
    cleaned = re.sub(r'[\\/:*?"<>|#^\[\]]+', " ", str(name))
    cleaned = _WS_RE.sub(" ", cleaned).strip(" .")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" .")
    return cleaned or "Untitled"


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def humanize_metric(metric: Mapping[str, Any]) -> str:
    """Render a stored metric row (value + unit) for Markdown tables."""
    value = metric.get("value")
    unit = metric.get("unit") or ""
    if value is None:
        return "n/a"
    value = float(value)
    if unit == "%":
        return f"{value:,.2f}%"
    if unit.startswith("USD"):
        if unit.endswith("/share"):
            return f"${value:,.2f}/share"
        return "$" + human_int(value)
    if unit == "employees":
        return f"{value:,.0f} employees"
    return f"{value:,.4g} {unit}".strip()


def human_int(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    for unit, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(value) >= scale:
            return f"{value / scale:,.1f}{unit}"
    return f"{value:,.0f}"
