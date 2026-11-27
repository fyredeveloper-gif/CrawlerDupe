"""Crawlers: built-in sources plus a plugin loader."""

from .base import BaseCrawler, CrawlContext
from .earnings_transcripts import EarningsTranscriptCrawler
from .fred import FredCrawler
from .local_folder import LocalFolderCrawler
from .registry import build_crawler, discover_crawlers
from .rss import RSSCrawler
from .sec_edgar import SECEdgarCrawler

BUILTIN = {
    cls.name: cls
    for cls in (
        LocalFolderCrawler,
        SECEdgarCrawler,
        FredCrawler,
        EarningsTranscriptCrawler,
        RSSCrawler,
    )
}

__all__ = [
    "BaseCrawler",
    "CrawlContext",
    "EarningsTranscriptCrawler",
    "FredCrawler",
    "LocalFolderCrawler",
    "SECEdgarCrawler",
    "RSSCrawler",
    "BUILTIN",
    "build_crawler",
    "discover_crawlers",
]
