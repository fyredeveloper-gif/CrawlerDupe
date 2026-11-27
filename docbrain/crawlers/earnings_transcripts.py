"""Earnings call transcripts.

Transcripts are usually behind a subscription, so this crawler does not scrape a
specific vendor. Point it at transcript files you already have, or at pages you
are licensed to fetch:

    [crawler.earnings_transcripts]
    enabled = true
    paths = ["~/research/transcripts"]
    urls = []

It detects company, ticker, fiscal quarter, call participants and the
prepared-remarks/Q&A structure, then prepends a compact header so retrieval can
answer "what did management guide on the call" without losing the source text.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterator

from ..models import Entity, RawDoc
from ..parsers import parse_bytes, parse_html
from ..parsers.markdown import split_frontmatter
from ..utils import normalize_text, truncate
from .base import BaseCrawler

_TRANSCRIPT_SUFFIXES = (".md", ".markdown", ".txt", ".html", ".htm")

# Titles only, so a speaker line that has been joined with the first sentence
# still yields "Chief Executive Officer" rather than half the paragraph.
_ROLE_PATTERN = (
    r"(?:Chief [A-Z][a-z]+(?: [A-Z][a-z]+)? Officer|Senior Vice President|Vice President"
    r"|President|Chairman|Chairwoman|CEO|CFO|COO|CTO|Managing Director|General Counsel"
    r"|Head of [A-Z][a-z]+|Co-Founder|Founder|Analyst|Operator)"
)
_SPEAKER_RE = re.compile(
    rf"^\s*([A-Z][A-Za-z.'’\-]+(?:\s+[A-Z][A-Za-z.'’\-]+){{1,2}})\s*(?:--|—|–)\s*"
    rf"(?:(?:[A-Z][A-Za-z&.'\- ]{{2,40}})\s*(?:--|—|–)\s*)?({_ROLE_PATTERN})",
    re.M,
)
_QUARTER_RES = (
    re.compile(r"\bQ([1-4])\s*(?:FY)?\s*'?(\d{2,4})\b", re.I),
    re.compile(r"\b(first|second|third|fourth)\s+quarter(?:\s+of)?\s+(?:fiscal\s+)?(\d{4})\b", re.I),
)
_WORD_QUARTERS = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
_TICKER_RE = re.compile(r"\b(?:NASDAQ|NYSE|NYSE American|TSX|LSE)[:\s]+([A-Z]{1,5})\b")
_PREPARED_RE = re.compile(r"^\s*(prepared remarks|opening remarks|presentation)\s*:?\s*$", re.I | re.M)
_QA_RE = re.compile(r"^\s*(questions? and answers?|question[- ]and[- ]answer|q\s*&\s*a)\s*:?\s*$", re.I | re.M)
_FILENAME_TICKER_RE = re.compile(r"^([A-Z]{1,5})[_\-]")


def _first(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return str(value[0]).strip() if value else ""
    return str(value).strip() if value else ""


def _normalize_year(raw: str) -> str:
    raw = str(raw).strip("'")
    return f"20{raw}" if len(raw) == 2 else raw


class EarningsTranscriptCrawler(BaseCrawler):
    name = "earnings_transcripts"
    description = "Ingest earnings call transcripts from local dumps or configured URLs."
    defaults = {
        "paths": [],
        "urls": [],
        "kind": "earnings_transcript",
        "tags": ["public", "transcript"],
        "max_chars": 200_000,
    }

    def crawl(self) -> Iterator[RawDoc]:
        for path in self._files():
            try:
                yield self._from_file(path)
            except Exception as exc:
                self.log.warning("transcript %s failed: %s", path, exc)
        for url in self.param("urls") or []:
            try:
                page = self.fetch(str(url))
                parsed = parse_html(page.text, max_chars=int(self.param("max_chars", 200_000)))
                yield RawDoc(
                    source=self.name,
                    external_id=str(url),
                    title=parsed.title or str(url),
                    text=normalize_text(parsed.text),
                    url=str(url),
                    kind=str(self.param("kind", "earnings_transcript")),
                    metadata={"parser": parsed.metadata.get("parser", "html"), "source_url": str(url)},
                    tags=[str(t) for t in self.param("tags", [])],
                )
            except Exception as exc:
                self.log.warning("transcript URL %s failed: %s", url, exc)

    def _files(self) -> list[Path]:
        out: list[Path] = []
        for entry in self.param("paths") or []:
            path = Path(str(entry)).expanduser()
            path = path if path.is_absolute() else self.config.root / path
            if path.is_dir():
                out.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in _TRANSCRIPT_SUFFIXES))
            elif path.exists():
                out.append(path)
            else:
                self.log.warning("transcript path does not exist: %s", path)
        return out

    def _from_file(self, path: Path) -> RawDoc:
        data = path.read_bytes()
        parsed = parse_bytes(data, path.name, max_chars=int(self.param("max_chars", 200_000)))
        frontmatter: dict[str, Any] = {}
        if path.suffix.lower() in (".md", ".markdown"):
            frontmatter, _ = split_frontmatter(data.decode("utf-8", errors="replace"))
        title = str(frontmatter.get("title") or parsed.title or path.stem.replace("_", " "))
        published = str(frontmatter.get("date") or frontmatter.get("published") or "")
        if not published:
            match = re.search(r"(\d{4}-\d{2}-\d{2})", path.stem)
            published = match.group(1) if match else ""
        return RawDoc(
            source=self.name,
            external_id=str(path.resolve().relative_to(self.config.root)) if self._inside_root(path) else str(path.resolve()),
            title=title,
            text=normalize_text(parsed.text),
            path=str(path),
            published_at=published or None,
            kind=str(frontmatter.get("kind") or self.param("kind", "earnings_transcript")),
            metadata={
                "parser": parsed.metadata.get("parser", "text"),
                "frontmatter": frontmatter,
            },
            tags=list(dict.fromkeys([*[str(t) for t in self.param("tags", [])], *self._tags(frontmatter)])),
        )

    def _inside_root(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.config.root)
            return True
        except ValueError:
            return False

    def _tags(self, frontmatter: dict[str, Any]) -> list[str]:
        tags = frontmatter.get("tags") or []
        if isinstance(tags, str):
            return [t.strip() for t in tags.split(",") if t.strip()]
        return [str(t) for t in tags]

    # -- enrichment -------------------------------------------------------
    def enrich(self, raw: RawDoc) -> RawDoc:
        frontmatter = raw.metadata.get("frontmatter") or {}
        text = raw.text
        company = (
            _first(frontmatter.get("companies"))
            or _first(frontmatter.get("company"))
            or str(raw.metadata.get("company") or "")
        )
        ticker = (
            _first(frontmatter.get("tickers"))
            or _first(frontmatter.get("ticker"))
            or str(raw.metadata.get("ticker") or "")
        )
        quarter = str(frontmatter.get("quarter") or "") or self._quarter(raw.title, text)
        company = company or self._company_from_title(raw.title)
        ticker = ticker or self._ticker(raw.title, raw.external_id, text)
        participants = self._participants(text)
        sections = self._sections(text)

        header = [f"Company: {company or 'unknown'}"]
        if ticker:
            header.append(f"Ticker: {ticker}")
        if quarter:
            header.append(f"Quarter: {quarter}")
        if raw.published_at:
            header.append(f"Call date: {raw.published_at}")
        if participants:
            header.append(
                "Participants: "
                + "; ".join(f"{p['name']} ({p['role']})" if p["role"] else p["name"] for p in participants[:10])
            )
        if sections:
            header.append("Sections: " + ", ".join(sections))
        raw.text = truncate("\n".join(header) + "\n\n" + text, int(self.param("max_chars", 200_000)))

        if company:
            raw.entities.append(Entity(name=company, type="company", salience=4.0))
            raw.metadata["company"] = company
        if ticker:
            raw.entities.append(
                Entity(name=ticker, type="ticker", salience=4.0, identifiers={"ticker": ticker})
            )
            raw.metadata["ticker"] = ticker
        for person in participants[:12]:
            raw.entities.append(Entity(name=person["name"], type="person", salience=2.5))

        raw.metadata.update(
            {
                "quarter": quarter,
                "participants": participants,
                "sections": sections,
                "questions": self._question_count(text),
                "transcript": True,
            }
        )
        raw.tags = list(dict.fromkeys([*raw.tags, "earnings-call"]))
        if quarter:
            raw.tags.append(quarter.lower().replace(" ", "-"))
        if company and quarter:
            raw.title = f"{company} {quarter} earnings call"
        return raw

    def _quarter(self, title: str, text: str) -> str:
        for pattern in _QUARTER_RES:
            for source in (title, text[:4000]):
                match = pattern.search(source)
                if not match:
                    continue
                first, second = match.group(1), match.group(2)
                if first.isdigit():
                    return f"Q{first} {_normalize_year(second)}"
                return f"Q{_WORD_QUARTERS[first.lower()]} {second}"
        return ""

    def _company_from_title(self, title: str) -> str:
        match = re.match(
            r"^(.{2,60}?)\s*(?:\([A-Z]{1,5}\))?\s+(?:Q[1-4]"
            r"|first quarter|second quarter|third quarter|fourth quarter"
            r"|earnings call|earnings conference call)",
            title,
            re.I,
        )
        if match:
            return match.group(1).strip(" -–—")
        return ""

    def _ticker(self, title: str, external_id: str, text: str) -> str:
        for source in (title, text[:1500]):
            match = _TICKER_RE.search(source)
            if match:
                return match.group(1)
        name = Path(external_id).name
        match = _FILENAME_TICKER_RE.match(name)
        return match.group(1) if match else ""

    def _participants(self, text: str) -> list[dict[str, str]]:
        seen: set[str] = set()
        participants: list[dict[str, str]] = []
        for match in _SPEAKER_RE.finditer(text[:12000]):
            name = re.sub(r"\s+", " ", match.group(1)).strip()
            role = re.sub(r"\s+", " ", match.group(2)).strip()
            if name.lower() in {"operator", "question", "answer"} or name in seen:
                continue
            seen.add(name)
            participants.append({"name": name, "role": role})
        return participants

    def _sections(self, text: str) -> list[str]:
        found: list[str] = []
        if _PREPARED_RE.search(text):
            found.append("Prepared Remarks")
        if _QA_RE.search(text):
            found.append("Questions and Answers")
        return found

    def _question_count(self, text: str) -> int:
        qa = _QA_RE.search(text)
        body = text[qa.end():] if qa else text
        return min(len(re.findall(r"\?\s*$", body, re.M)), 200)
