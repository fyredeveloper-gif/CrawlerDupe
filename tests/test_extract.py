"""Extraction tests: the structured layer the graph depends on."""

from __future__ import annotations

from docbrain.extract.entities import extract_entities
from docbrain.extract.metrics import extract_metrics, summarize_metrics


def test_metrics_units_and_periods():
    text = (
        "Total net sales were $391.0 billion in fiscal 2024. "
        "Gross margin was 46.2%, up from 44.1% in fiscal 2023. "
        "The company employed approximately 164,000 full-time employees as of September 28, 2024."
    )
    metrics = {metric.name: metric for metric in extract_metrics(text)}

    assert "revenue" in metrics
    assert metrics["revenue"].value == 391_000_000_000
    assert metrics["revenue"].unit == "USD"
    assert metrics["revenue"].period == "FY2024"

    assert metrics["gross_margin"].value == 46.2
    assert metrics["gross_margin"].unit == "%"

    assert metrics["headcount"].value == 164_000
    assert metrics["headcount"].unit == "employees"

    # The date inside the headcount sentence must not create a bogus metric.
    assert all(metric.value != 28 for metric in metrics.values())


def test_metrics_quarter_period():
    metrics = extract_metrics("Revenue was $91.4 billion for the fourth quarter of 2024.")
    assert metrics
    assert metrics[0].name == "revenue"
    assert metrics[0].value == 91_400_000_000
    assert metrics[0].period == "Q4 2024"


def test_summarize_keeps_latest():
    metrics = extract_metrics(
        "Revenue was $10.0 billion in fiscal 2023. Revenue was $12.0 billion in fiscal 2024."
    )
    summary = {m.name: m for m in summarize_metrics(metrics)}
    assert summary["revenue"].value == 12_000_000_000
    assert summary["revenue"].period == "FY2024"


def test_entities_company_ticker_person_theme():
    text = (
        "Apple Inc. reported results. Shares of Apple Inc. trade on NASDAQ: AAPL. "
        "Tim Cook, CEO, said artificial intelligence features drove upgrades. "
        "The company operates in China and the United States."
    )
    entities = {(e.type, e.key): e for e in extract_entities(text, watchlist_tickers=["AAPL"])}

    assert ("company", "apple") in entities
    assert entities[("company", "apple")].name.startswith("Apple")
    assert ("ticker", "AAPL") in entities
    assert ("person", "tim cook") in entities
    assert ("theme", "artificial intelligence") in entities
    assert ("location", "china") in entities


def test_known_entities_are_reused():
    known = {"apple": ("Apple Inc.", "company")}
    entities = extract_entities("I added to Apple after the services print.", known_entities=known)
    assert any(e.key == "apple" and e.type == "company" for e in entities)
    assert any(e.name == "Apple Inc." for e in entities)


def test_corp_suffix_connector():
    entities = extract_entities("JPMorgan Chase & Co. and Bank of America Corporation reported.")
    keys = {e.key for e in entities if e.type == "company"}
    assert "jpmorgan chase" in keys
    assert "bank of america" in keys
