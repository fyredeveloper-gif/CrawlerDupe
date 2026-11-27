"""Core data records. Deliberately plain dataclasses: easy to serialize, easy to extend."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .utils import doc_id_for, name_key, parse_date, word_count

ENTITY_TYPES = ("company", "ticker", "person", "theme", "location", "product", "other")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Entity:
    """A named thing mentioned in a document."""

    name: str
    type: str = "other"
    count: int = 1
    salience: float = 1.0
    identifiers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = (self.name or "").strip()
        if self.type not in ENTITY_TYPES:
            self.type = "other"

    @property
    def key(self) -> str:
        # Tickers are case-sensitive identifiers, everything else is normalized.
        if self.type == "ticker":
            return self.name.upper()
        return name_key(self.name)

    @property
    def entity_id(self) -> str:
        return f"{self.type}:{self.key}"

    def merge(self, other: "Entity") -> None:
        self.count += other.count
        self.salience = max(self.salience, other.salience)
        self.identifiers.update({k: v for k, v in other.identifiers.items() if v})
        if len(other.name) > len(self.name) and self.type == "company":
            # Prefer the fuller legal name ("Apple Inc." over "Apple").
            self.name = other.name


@dataclass
class Metric:
    """A structured numeric fact pulled from a document."""

    name: str
    value: float | None = None
    unit: str = ""
    period: str = ""
    raw: str = ""
    context: str = ""
    entity_name: str = ""

    def __post_init__(self) -> None:
        self.name = (self.name or "").strip().lower()
        self.unit = (self.unit or "").strip()
        self.period = (self.period or "").strip()

    def key(self) -> tuple:
        return (self.name, round(self.value, 6) if self.value is not None else None, self.period)


@dataclass
class RawDoc:
    """What a crawler yields: text plus provenance, before enrichment."""

    source: str
    external_id: str
    title: str
    text: str
    url: str | None = None
    path: str | None = None
    published_at: str | None = None
    kind: str = "document"
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    metrics: list[Metric] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.published_at = parse_date(self.published_at)
        self.text = self.text or ""
        self.title = (self.title or "").strip() or (self.external_id or "Untitled")

    @property
    def doc_id(self) -> str:
        return doc_id_for(self.source, self.external_id)


@dataclass
class Document:
    """A fully processed document ready for storage and the vault."""

    doc_id: str
    source: str
    external_id: str
    title: str
    text: str
    url: str | None = None
    path: str | None = None
    published_at: str | None = None
    kind: str = "document"
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    metrics: list[Metric] = field(default_factory=list)
    word_count: int = 0
    ingested_at: str = field(default_factory=_now)

    @classmethod
    def from_raw(cls, raw: RawDoc) -> "Document":
        return cls(
            doc_id=raw.doc_id,
            source=raw.source,
            external_id=raw.external_id,
            title=raw.title,
            text=raw.text,
            url=raw.url,
            path=raw.path,
            published_at=raw.published_at,
            kind=raw.kind,
            metadata=dict(raw.metadata),
            tags=list(dict.fromkeys(raw.tags)),
            entities=list(raw.entities),
            metrics=list(raw.metrics),
            word_count=word_count(raw.text),
        )


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    ordinal: int
    text: str
    embedding: list[float] | None = None


@dataclass
class Hit:
    """A search result."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    source: str = ""
    url: str | None = None
    published_at: str | None = None
    kind: str = ""
    ordinal: int = 0


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Hit] = field(default_factory=list)
    connections: list[dict[str, Any]] = field(default_factory=list)
    backend: str = ""
    elapsed_ms: int = 0


@dataclass
class RunReport:
    crawler: str
    started_at: str = field(default_factory=_now)
    finished_at: str = ""
    status: str = "running"
    docs_new: int = 0
    docs_updated: int = 0
    docs_skipped: int = 0
    docs_failed: int = 0
    chunks: int = 0
    entities: int = 0
    metrics: int = 0
    message: str = ""

    def finish(self, status: str = "ok", message: str = "") -> "RunReport":
        self.status = status
        self.finished_at = _now()
        self.message = message or self.message
        return self

    def summary(self) -> str:
        return (
            f"{self.crawler}: {self.docs_new} new, {self.docs_updated} updated, "
            f"{self.docs_skipped} unchanged, {self.docs_failed} failed "
            f"({self.chunks} chunks, {self.metrics} metrics)"
        )
