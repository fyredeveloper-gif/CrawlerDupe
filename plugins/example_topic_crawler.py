"""Template: a crawler for a specialized topic source.

Copy this file, rename it (e.g. `plugins/utility_rate_filings.py`), and edit the
three marked sections. It will be discovered automatically - no imports or
registration needed. Enable it in config/crawlers.toml:

    [crawler.example_topic]
    enabled = true
    start_urls = ["https://example.com/research"]
    link_pattern = "/research/"
    max_pages = 10

What the pipeline gives you for free:
  * HTML -> clean text, Markdown/PDF support via `self.article` / parsers
  * entity + financial-metric extraction over the text
  * SQLite storage with full-text + vector indexes
  * Obsidian notes, backlinks and graph edges
  * dashboard visibility and run logging

What you add: discovery + any source-specific structured facts (in `enrich`).
"""

from __future__ import annotations

import re
from typing import Iterator
from urllib.parse import urljoin, urlparse

from docbrain.crawlers.base import BaseCrawler
from docbrain.models import Entity, Metric, RawDoc


class ExampleTopicCrawler(BaseCrawler):
    # 1) Identity ---------------------------------------------------------
    name = "example_topic"
    description = "Example: crawl a topic hub and tag it with domain-specific metrics."
    defaults = {
        "start_urls": [],
        "link_pattern": "",
        "max_pages": 5,
        "kind": "article",
        "tags": ["example"],
        "include_pdf_links": False,
    }
    # A reusable regex for whatever your source prints, e.g. "Utilization: 87.4%".
    custom_metric_re = re.compile(
        r"\b(?P<label>utilization|capacity factor|subscribers|backlog)\b"
        r"[^.\n]{0,40}?(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%|GW|MW|TB)?",
        re.I,
    )

    # 2) Discovery --------------------------------------------------------
    def crawl(self) -> Iterator[RawDoc]:
        start_urls = self.param("start_urls") or []
        if not start_urls:
            self.log.warning("%s has no start_urls configured", self.name)
            return

        seen: set[str] = set()
        pages = 0
        for start in start_urls:
            try:
                response = self.fetch(start)
            except Exception as exc:
                self.log.warning("could not fetch %s: %s", start, exc)
                continue

            yield self._to_document(start, response.text)
            pages += 1

            if not self.param("link_pattern"):
                continue
            pattern = str(self.param("link_pattern"))
            for href in self._links(response.text, start):
                if pattern not in href or href in seen:
                    continue
                seen.add(href)
                if pages >= int(self.param("max_pages", 5)):
                    return
                try:
                    page = self.fetch(href)
                except Exception as exc:
                    self.log.warning("could not fetch %s: %s", href, exc)
                    continue
                yield self._to_document(href, page.text)
                pages += 1

    def _links(self, html: str, base: str) -> list[str]:
        """Small, safe href extractor - avoids a BeautifulSoup round trip twice."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        base_host = urlparse(base).netloc
        out: list[str] = []
        for anchor in soup.find_all("a", href=True):
            url = urljoin(base, anchor["href"]).split("#")[0]
            if urlparse(url).netloc == base_host and url.startswith("http"):
                out.append(url)
        return out

    def _to_document(self, url: str, html: str) -> RawDoc:
        doc = self.article(url, html=html, kind=str(self.param("kind", "article")))
        doc.tags = list(dict.fromkeys([*doc.tags, *[str(t) for t in self.param("tags", [])]]))
        doc.metadata["source_url"] = url
        return doc

    # 3) Source-specific enrichment --------------------------------------
    def enrich(self, raw: RawDoc) -> RawDoc:
        """Add facts only this source provides.

        Everything here is additive: entities and metrics are merged with the
        generic extractors, and metadata lands in the vault frontmatter.
        """
        for match in self.custom_metric_re.finditer(raw.text):
            unit = (match.group("unit") or "").upper()
            if unit == "%":
                canonical_unit = "%"
            elif unit in {"GW", "MW"}:
                canonical_unit = unit
            else:
                canonical_unit = ""
            raw.metrics.append(
                Metric(
                    name=match.group("label").lower().replace(" ", "_"),
                    value=float(match.group("value")),
                    unit=canonical_unit,
                    raw=match.group(0).strip(),
                    context=raw.text[max(0, match.start() - 80): match.end() + 80].strip(),
                )
            )

        # Example: a page about a named project should link that project entity.
        project = (raw.metadata.get("frontmatter") or {}).get("project")
        if project:
            raw.entities.append(Entity(name=str(project), type="product", salience=3.0))
            raw.metadata["project"] = project

        raw.tags.append("example-topic")
        return raw


# The loader looks for this symbol (a BaseCrawler subclass is also detected).
CRAWLER = ExampleTopicCrawler
