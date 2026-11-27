"""FRED and earnings-transcript crawler tests (offline, no network)."""

from __future__ import annotations

import pytest

from docbrain.crawlers.earnings_transcripts import EarningsTranscriptCrawler
from docbrain.crawlers.fred import FredCrawler, normalize_units


def test_unit_normalization():
    assert normalize_units("Billions of Dollars") == ("USD", 1e9)
    assert normalize_units("Percent") == ("%", 1.0)
    assert normalize_units("Index 1982-1984=100") == ("index", 1.0)


def test_fred_offline_series(crawl_ctx, sample_root):
    crawler = FredCrawler(
        {
            "offline": True,
            "offline_dir": str(sample_root / "fred"),
            "series": ["GDP", "CPIAUCSL", "FEDFUNDS"],
        },
        crawl_ctx,
    )
    docs = [crawler.enrich(doc) for doc in crawler.crawl()]
    assert len(docs) == 3

    gdp = next(doc for doc in docs if doc.external_id == "fred/GDP")
    assert gdp.title.startswith("FRED: Gross Domestic Product")
    assert gdp.published_at == "2024-10-01"
    assert gdp.kind == "macro_series"
    assert gdp.metadata["series_id"] == "GDP"
    assert gdp.metadata["observations"] == 12
    assert "29,374" in gdp.text

    latest = next(metric for metric in gdp.metrics if metric.period == "2024-10-01")
    assert latest.name == "fred_gdp"
    assert latest.value == pytest.approx(29_374.4 * 1e9)
    assert latest.unit == "USD"

    prior = next(metric for metric in gdp.metrics if metric.period == "2023-10-01")
    assert prior.value == pytest.approx(27_956.1 * 1e9)

    assert any(e.type == "theme" and e.name == "Economic Growth" for e in gdp.entities)

    fed = next(doc for doc in docs if doc.external_id == "fred/FEDFUNDS")
    assert fed.metrics[0].unit == "%"
    assert fed.metrics[0].value == pytest.approx(4.48)


def test_fred_requires_api_key_when_online(crawl_ctx, monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "")
    crawler = FredCrawler({"offline": False, "api_key": "", "series": ["GDP"]}, crawl_ctx)
    with pytest.raises(RuntimeError, match="FRED requires an API key"):
        list(crawler.crawl())


def test_fred_online_cache_is_keyed_by_limit(crawl_ctx, monkeypatch):
    calls: list[str] = []

    def fake_get_json(url, **_kwargs):
        calls.append(url)
        if url.endswith("/observations"):
            return {"observations": [{"date": "2024-10-01", "value": "29374.4"}]}
        return {
            "seriess": [
                {
                    "title": "Gross Domestic Product",
                    "units": "Billions of Dollars",
                    "frequency": "Quarterly",
                    "seasonal_adjustment": "Seasonally Adjusted",
                }
            ]
        }

    crawler = FredCrawler({"offline": False, "api_key": "test", "series": ["GDP"], "limit": 4}, crawl_ctx)
    monkeypatch.setattr(crawler, "get_json", fake_get_json)

    first = crawler._online_payload("GDP")
    assert crawler._online_payload("GDP") == first
    assert len(calls) == 2  # series metadata + observations, then served from cache

    crawler.params["limit"] = 12
    crawler._online_payload("GDP")
    assert len(calls) == 4  # a wider window must not reuse the shorter cached payload


def test_earnings_transcript_single_value_frontmatter(crawl_ctx, tmp_path):
    path = tmp_path / "call.md"
    path.write_text(
        "---\n"
        "title: Acme Q3 2025 Earnings Call Transcript\n"
        "company: Acme Corp\n"
        "ticker: ACME\n"
        "quarter: Q3 2025\n"
        "---\n\n"
        "Jane Doe -- Chief Financial Officer\n"
        "Revenue was $1.2 billion.\n",
        encoding="utf-8",
    )
    crawler = EarningsTranscriptCrawler({"paths": [str(path)]}, crawl_ctx)

    doc = crawler.enrich(next(crawler.crawl()))

    assert doc.metadata["company"] == "Acme Corp"
    assert doc.metadata["ticker"] == "ACME"
    assert any(e.type == "ticker" and e.name == "ACME" for e in doc.entities)


def test_company_from_title_ignores_ticker_parenthetical(crawl_ctx):
    crawler = EarningsTranscriptCrawler({}, crawl_ctx)
    assert crawler._company_from_title("Apple Inc. (AAPL) Q4 2024 Earnings Call Transcript") == "Apple Inc."


def test_earnings_transcript_enrichment(crawl_ctx, sample_root):
    crawler = EarningsTranscriptCrawler({"paths": [str(sample_root / "transcripts")]}, crawl_ctx)
    raws = list(crawler.crawl())
    assert len(raws) == 2

    docs = [crawler.enrich(raw) for raw in raws]
    aapl = next(doc for doc in docs if "AAPL" in doc.external_id)
    assert aapl.kind == "earnings_transcript"
    assert aapl.metadata["quarter"] == "Q4 2024"
    assert aapl.published_at == "2024-10-31"
    assert "Company: Apple Inc." in aapl.text
    assert "Questions and Answers" in aapl.metadata["sections"]

    names = {person["name"] for person in aapl.metadata["participants"]}
    assert {"Tim Cook", "Luca Maestri"} <= names
    assert any(e.type == "person" and e.name == "Tim Cook" for e in aapl.entities)
    assert any(e.type == "company" and e.key == "apple" for e in aapl.entities)
    assert any(e.type == "ticker" and e.name == "AAPL" for e in aapl.entities)
    assert aapl.title == "Apple Inc. Q4 2024 earnings call"

    xom = next(doc for doc in docs if "XOM" in doc.external_id)
    assert any(e.key == "exxon mobil" for e in xom.entities if e.type == "company")
    assert "data center" in xom.text.lower()
