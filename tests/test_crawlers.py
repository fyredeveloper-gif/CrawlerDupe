"""Crawler framework tests: discovery, local files, offline EDGAR, RSS parsing."""

from __future__ import annotations

from pathlib import Path

from docbrain.config import load_config
from docbrain.crawlers.local_folder import LocalFolderCrawler
from docbrain.crawlers.registry import discover_crawlers
from docbrain.crawlers.rss import parse_feed
from docbrain.crawlers.sec_edgar import SECEdgarCrawler


def test_builtin_and_plugin_discovery():
    config = load_config(root=Path(__file__).resolve().parents[1])
    crawlers = discover_crawlers(config)
    for name in ("local_folder", "sec_edgar", "fred", "earnings_transcripts", "rss"):
        assert name in crawlers
    assert "example_topic" in crawlers  # bundled plugin template


def test_local_folder_reads_frontmatter(crawl_ctx, sample_root):
    crawler = LocalFolderCrawler({"paths": [str(sample_root / "research")]}, crawl_ctx)
    docs = list(crawler.crawl())
    assert len(docs) >= 3
    energy = next(d for d in docs if "energy" in d.external_id)
    assert energy.published_at == "2025-02-10"
    assert "energy" in energy.tags
    assert energy.kind == "note"
    assert energy.metadata["frontmatter"]["title"]
    assert any(e.key == "exxon mobil" for e in energy.entities)


def test_sec_offline_fixtures(crawl_ctx, sample_root):
    crawler = SECEdgarCrawler(
        {"offline": True, "offline_dir": str(sample_root / "sec"), "forms": ["10-K", "8-K"], "max_filings": 5},
        crawl_ctx,
    )
    docs = list(crawler.crawl())
    assert len(docs) == 2
    tenk = next(d for d in docs if d.kind == "sec_10k")
    assert tenk.metadata["ticker"] == "AAPL"
    assert tenk.published_at == "2024-11-01"
    assert "391.0 billion" in tenk.text
    assert any(e.type == "ticker" and e.name == "AAPL" for e in tenk.entities)
    assert tenk.metadata["sections"], "section headings should be detected"


def test_rss_feed_parsing():
    xml = """<?xml version="1.0"?>
    <rss version="2.0"><channel><title>Feed</title>
      <item>
        <title>Utilities revise load forecasts</title>
        <link>https://example.com/a</link>
        <pubDate>Mon, 20 Jan 2025 08:00:00 GMT</pubDate>
        <description>Data center demand is rising.</description>
        <category>energy</category>
      </item>
    </channel></rss>"""
    items = parse_feed(xml)
    assert len(items) == 1
    assert items[0]["title"] == "Utilities revise load forecasts"
    assert items[0]["link"] == "https://example.com/a"
    assert items[0]["tags"] == ["energy"]


def test_atom_feed_parsing():
    xml = """<?xml version="1.0"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><title>Note</title><link href="https://example.com/b"/>
      <published>2025-01-02T00:00:00Z</published><summary>Summary text</summary></entry>
    </feed>"""
    items = parse_feed(xml)
    assert items[0]["link"] == "https://example.com/b"
    assert items[0]["published"].startswith("2025-01-02")
