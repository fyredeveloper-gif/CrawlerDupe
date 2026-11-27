"""RSS / Atom crawler.

Feed summaries are often just a teaser, so by default the linked article is
fetched and cleaned too. Both paths produce normal documents in the brain.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any, Iterator

from ..models import RawDoc
from ..parsers.html import html_to_text
from ..utils import normalize_text, truncate
from .base import BaseCrawler


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def parse_feed(xml_text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text.encode("utf-8", "ignore") if isinstance(xml_text, str) else xml_text)
    items: list[dict[str, Any]] = []
    for node in root.iter():
        if _local(node.tag) not in ("item", "entry"):
            continue
        record: dict[str, Any] = {"title": "", "link": "", "summary": "", "published": "", "tags": []}
        for child in node:
            tag = _local(child.tag)
            if tag == "title":
                record["title"] = _text(child)
            elif tag == "link":
                record["link"] = child.get("href") or _text(child) or record["link"]
            elif tag in ("pubdate", "published", "updated", "date"):
                record["published"] = record["published"] or _text(child)
            elif tag in ("description", "summary", "content", "encoded"):
                record["summary"] = record["summary"] or _text(child)
            elif tag == "category":
                value = child.get("term") or _text(child)
                if value:
                    record["tags"].append(value)
        if record["title"] or record["link"]:
            items.append(record)
    return items


class RSSCrawler(BaseCrawler):
    name = "rss"
    description = "Follow RSS/Atom feeds and ingest the linked articles."
    defaults = {
        "feeds": [],
        "limit": 10,
        "fetch_article": True,
        "kind": "article",
    }

    def crawl(self) -> Iterator[RawDoc]:
        feeds = [f for f in (self.param("feeds") or []) if f]
        if not feeds:
            self.log.warning("rss crawler has no feeds configured")
            return
        limit = int(self.param("limit", 10))
        for feed_url in feeds:
            try:
                response = self.fetch(feed_url)
                items = parse_feed(response.text)
            except Exception as exc:
                self.log.warning("feed %s failed: %s", feed_url, exc)
                continue
            self.log.info("feed %s: %d items", feed_url, len(items))
            for item in items[:limit]:
                url = item.get("link") or ""
                try:
                    yield self._document(feed_url, item)
                except Exception as exc:
                    self.log.warning("item %s failed: %s", url or item.get("title"), exc)

    def _document(self, feed_url: str, item: dict[str, Any]) -> RawDoc:
        url = item["link"]
        title = item["title"] or url
        summary = item.get("summary") or ""
        text = ""
        metadata: dict[str, Any] = {"feed": feed_url, "tags": item.get("tags", [])}
        if self.param("fetch_article", True) and url.startswith("http"):
            try:
                response = self.fetch(url)
                parsed_text = html_to_text(response.text)
                text = normalize_text(parsed_text)
                metadata["fetched_article"] = True
            except Exception as exc:
                self.log.debug("could not fetch %s: %s", url, exc)
        if len(text) < 400:
            text = normalize_text(re.sub(r"<[^>]+>", " ", summary))
            metadata["fetched_article"] = False
        external = url or f"{feed_url}#{title}"
        return RawDoc(
            source=self.name,
            external_id=truncate(external, 300),
            title=title,
            text=truncate(text, self.config.max_chars_per_doc),
            url=url or None,
            published_at=item.get("published") or None,
            kind=str(self.param("kind", "article")),
            metadata=metadata,
            tags=[str(t) for t in item.get("tags", [])][:10],
        )
