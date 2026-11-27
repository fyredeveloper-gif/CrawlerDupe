"""The crawler plugin contract.

A crawler's only job is to yield `RawDoc`s. Parsing helpers, structured
extraction, storage, graph building and vault writing are handled by the
pipeline, so every crawler - built-in or your own - gets the same treatment.

Minimal crawler:

    from docbrain.crawlers.base import BaseCrawler
    from docbrain.models import RawDoc

    class MyCrawler(BaseCrawler):
        name = "my_topic"
        description = "Scrape my niche source"
        defaults = {"urls": []}

        def crawl(self):
            for url in self.params["urls"]:
                html = self.fetch(url).text
                yield self.article(url, html)

    CRAWLER = MyCrawler
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Iterator
from urllib.parse import urlparse

from ..config import Config
from ..models import RawDoc
from ..parsers.html import parse_html
from ..store import Store


@dataclass
class CrawlContext:
    """Shared services handed to every crawler instance."""

    config: Config
    store: Store
    logger: logging.Logger
    _client: Any = None
    _last_request: dict[str, float] = field(default_factory=dict)

    @property
    def cache_dir(self) -> Path:
        path = self.config.cache_dir
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def client(self) -> Any:
        if self._client is None:
            import httpx

            http = self.config.get("http", {})
            self._client = httpx.Client(
                timeout=float(http.get("timeout", 30)),
                follow_redirects=True,
                headers={
                    "User-Agent": http.get("user_agent") or "docbrain/0.1",
                    "Accept": "text/html,application/xhtml+xml,application/json,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.8",
                },
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def throttle(self, url: str) -> None:
        """Be polite: at most one request per `http.min_delay` per host."""
        delay = float(self.config.get("http", {}).get("min_delay", 0.2))
        host = urlparse(url).netloc
        last = self._last_request.get(host, 0.0)
        wait = delay - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        self._last_request[host] = time.monotonic()


class BaseCrawler(ABC):
    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    defaults: ClassVar[dict[str, Any]] = {}

    def __init__(self, params: dict[str, Any] | None, ctx: CrawlContext):
        self.params = {**self.defaults, **(params or {})}
        self.ctx = ctx
        self.config = ctx.config
        self.store = ctx.store
        self.log = ctx.logger

    # -- to implement -----------------------------------------------------
    @abstractmethod
    def crawl(self) -> Iterator[RawDoc]:
        """Yield documents. Raise on fatal errors; log and skip on per-item errors."""

    def enrich(self, raw: RawDoc) -> RawDoc:
        """Optional hook for crawler-specific entities/metrics/metadata."""
        return raw

    def finalize(self) -> None:
        """Optional hook after a successful crawl (cleanup, checkpointing)."""

    # -- helpers ----------------------------------------------------------
    def param(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def fetch(self, url: str, retries: int = 3, **kwargs: Any) -> Any:
        """GET with throttling, retries and backoff."""
        import httpx

        self.ctx.throttle(url)
        last_error: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                response = self.ctx.client.get(url, **kwargs)
                if response.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                return response
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"GET {url} failed after {retries} attempts: {last_error}")

    def get_json(self, url: str, **kwargs: Any) -> Any:
        return self.fetch(url, **kwargs).json()

    def article(self, url: str, html: str | None = None, title: str = "",
                kind: str = "article", published_at: str | None = None,
                metadata: dict[str, Any] | None = None) -> RawDoc:
        """Fetch (or accept) an HTML page and turn it into a RawDoc."""
        if html is None:
            html = self.fetch(url).text
        parsed = parse_html(html, max_chars=self.config.max_chars_per_doc)
        ext_id = urlparse(url).path.strip("/") or url
        return RawDoc(
            source=self.name,
            external_id=f"{urlparse(url).netloc}/{ext_id}"[:300],
            title=title or parsed.title or url,
            text=parsed.text,
            url=url,
            published_at=published_at,
            kind=kind,
            metadata={"parser": "html", **(metadata or {})},
        )
