"""FRED macro series crawler.

Pulls macroeconomic time series from the St. Louis Fed (FRED) and turns each one
into a document plus normalized metrics, so "what is the policy rate doing"
can be answered alongside your filings and notes.

API key: https://fred.stlouisfed.org/docs/api/api_key.html
Set it as FRED_API_KEY in `.env`, or `api_key` under [crawler.fred].

`offline = true` reads JSON fixtures from `offline_dir` (the demo default) with
the shape:

    {"series_id": "GDP", "title": "...", "units": "Billions of Dollars",
     "frequency": "Quarterly", "seasonal_adjustment": "Seasonally Adjusted",
     "observations": [{"date": "2024-10-01", "value": "29374.4"}]}
"""

from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from ..models import Entity, Metric, RawDoc
from ..utils import truncate
from .base import BaseCrawler

FRED_BASE = "https://api.stlouisfed.org/fred"

SERIES_LABELS = {
    "GDP": "Gross Domestic Product",
    "GDPC1": "Real Gross Domestic Product",
    "CPIAUCSL": "Consumer Price Index for All Urban Consumers",
    "CPILFESL": "Core Consumer Price Index",
    "FEDFUNDS": "Federal Funds Effective Rate",
    "DGS10": "10-Year Treasury Constant Maturity Rate",
    "UNRATE": "Unemployment Rate",
    "PAYEMS": "Total Nonfarm Payrolls",
    "M2SL": "M2 Money Stock",
    "PCE": "Personal Consumption Expenditures",
}

SERIES_THEMES = {
    "GDP": "Economic Growth",
    "GDPC1": "Economic Growth",
    "CPIAUCSL": "Inflation",
    "CPILFESL": "Inflation",
    "FEDFUNDS": "Macro Rates",
    "DGS10": "Macro Rates",
    "UNRATE": "Labor Market",
    "PAYEMS": "Labor Market",
    "M2SL": "Liquidity",
    "PCE": "Economic Growth",
}

CACHE_TTL_SECONDS = 6 * 3600


def normalize_units(units: str) -> tuple[str, float]:
    """FRED units -> (our unit, multiplier to base units)."""
    text = (units or "").lower()
    if "billion" in text and "dollar" in text:
        return "USD", 1e9
    if "million" in text and "dollar" in text:
        return "USD", 1e6
    if "thousand" in text and "dollar" in text:
        return "USD", 1e3
    if text.startswith("percent"):
        return "%", 1.0
    if "persons" in text:
        return "persons", 1e3 if "thousand" in text else 1.0
    if "index" in text:
        return "index", 1.0
    return units or "", 1.0


def _fmt(value: float) -> str:
    """Readable numbers in prose: 29,374 · 308.4 · 4.48."""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:,.1f}"
    return f"{value:,.2f}"


def _to_float(value: Any) -> float | None:
    if value in (None, "", "."):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _year_ago(observations: list[tuple[str, float]], latest_date: str) -> tuple[str, float] | None:
    # A malformed date must not drop the whole series, so the parsing stays inside one guard.
    try:
        current = date.fromisoformat(latest_date)
        target = current.replace(year=current.year - 1)
        exact = dict(observations).get(target.isoformat())
        if exact is not None:
            return target.isoformat(), exact
        nearest = min(observations, key=lambda item: abs((date.fromisoformat(item[0]) - target).days))
        if abs((date.fromisoformat(nearest[0]) - target).days) <= 45:
            return nearest
    except (TypeError, ValueError):
        return None
    return None


class FredCrawler(BaseCrawler):
    name = "fred"
    description = "Crawl FRED macroeconomic series as documents with normalized metrics."
    defaults = {
        "series": ["GDP", "CPIAUCSL", "FEDFUNDS"],
        "api_key": "",
        "limit": 24,                 # observations kept in the note text
        "offline": False,
        "offline_dir": "samples/fred",
        "kind": "macro_series",
    }

    # -- crawl ------------------------------------------------------------
    def crawl(self) -> Iterator[RawDoc]:
        if not self.param("offline", False) and not str(
            self.param("api_key") or os.environ.get("FRED_API_KEY", "")
        ).strip():
            raise RuntimeError(
                "FRED requires an API key. Set FRED_API_KEY in .env, or `api_key` under "
                "[crawler.fred]. Free key: https://fred.stlouisfed.org/docs/api/api_key.html"
            )
        series = self.param("series") or []
        if isinstance(series, dict):
            series = list(series.keys())
        ids = [str(item).strip().upper() for item in series if str(item).strip()]
        if not ids:
            self.log.warning("fred crawler has no series configured")
            return

        for series_id in ids:
            try:
                payload = self._offline_payload(series_id) if self.param("offline", False) else self._online_payload(series_id)
            except Exception as exc:
                self.log.warning("FRED series %s failed: %s", series_id, exc)
                continue
            doc = self._document(series_id, payload)
            if doc is not None:
                yield doc

    # -- payloads ---------------------------------------------------------
    def _offline_payload(self, series_id: str) -> dict[str, Any]:
        folder = Path(str(self.param("offline_dir", "samples/fred")))
        if not folder.is_absolute():
            folder = self.config.root / folder
        path = folder / f"{series_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"no FRED fixture at {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.setdefault("series_id", series_id)
        payload["offline_fixture"] = True
        return payload

    def _online_payload(self, series_id: str) -> dict[str, Any]:
        key = str(self.param("api_key") or os.environ.get("FRED_API_KEY", "")).strip()
        if not key:
            raise RuntimeError(
                "FRED requires an API key. Set FRED_API_KEY in .env, or `api_key` "
                "under [crawler.fred]. Free key: https://fred.stlouisfed.org/docs/api/api_key.html"
            )
        limit = int(self.param("limit", 24))
        # `limit` is part of the key: raising it must refetch instead of serving a shorter window.
        cache = self.ctx.cache_dir / "fred" / f"{series_id}-{limit}.json"
        if cache.exists() and time.time() - cache.stat().st_mtime < CACHE_TTL_SECONDS:
            try:
                return json.loads(cache.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass

        # The key travels in query params, never in the URL we log on failure.
        meta_payload = self.get_json(
            f"{FRED_BASE}/series",
            params={"series_id": series_id, "api_key": key, "file_type": "json"},
        )
        obs_payload = self.get_json(
            f"{FRED_BASE}/series/observations",
            params={
                "series_id": series_id, "api_key": key, "file_type": "json",
                "sort_order": "desc", "limit": limit,
            },
        )
        meta = (meta_payload.get("seriess") or [{}])[0]
        observations = list(reversed(obs_payload.get("observations") or []))
        payload = {
            "series_id": series_id,
            "title": meta.get("title") or SERIES_LABELS.get(series_id, series_id),
            "units": meta.get("units") or "",
            "frequency": meta.get("frequency") or "",
            "seasonal_adjustment": meta.get("seasonal_adjustment") or "",
            "observations": observations,
            "source_url": f"https://fred.stlouisfed.org/series/{series_id}",
        }
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    # -- conversion -------------------------------------------------------
    def _document(self, series_id: str, payload: dict[str, Any]) -> RawDoc | None:
        observations = [
            (str(item["date"]), value)
            for item in payload.get("observations", [])
            if (value := _to_float(item.get("value"))) is not None
        ]
        observations.sort(key=lambda item: item[0])
        if not observations:
            self.log.warning("FRED series %s has no usable observations", series_id)
            return None

        units = str(payload.get("units") or "")
        unit, scale = normalize_units(units)
        label = str(payload.get("title") or SERIES_LABELS.get(series_id, series_id))
        latest_date, latest_value = observations[-1]
        prior = _year_ago(observations, latest_date)
        limit = int(self.param("limit", 24))
        recent = observations[-limit:]

        lines = [
            f"{label} ({series_id}) is a macroeconomic time series published by the Federal Reserve "
            f"Bank of St. Louis through FRED.",
            f"Units: {units or 'as reported'}. Frequency: {payload.get('frequency') or 'unknown'}. "
            f"Seasonal adjustment: {payload.get('seasonal_adjustment') or 'not specified'}.",
            f"The latest observation is {latest_date} at {_fmt(latest_value)} {units or ''}".rstrip() + ".",
        ]
        if prior:
            change = latest_value - prior[1]
            direction = "up" if change >= 0 else "down"
            pct = (change / prior[1] * 100) if prior[1] else 0.0
            lines.append(
                f"One year earlier ({prior[0]}) it was {_fmt(prior[1])}; that is {direction} "
                f"{_fmt(abs(change))} ({pct:+.1f}%)."
            )
        lines += ["", "Recent observations:", "Date | Value"]
        lines += [f"{day} | {_fmt(value)}" for day, value in recent]
        text = "\n".join(lines)

        metrics = [
            Metric(
                name=f"fred_{series_id.lower()}",
                value=round(latest_value * scale, 4),
                unit=unit,
                period=latest_date,
                raw=f"{_fmt(latest_value)} {units}".strip(),
                context=truncate(lines[2], 300),
            )
        ]
        if prior:
            metrics.append(
                Metric(
                    name=f"fred_{series_id.lower()}",
                    value=round(prior[1] * scale, 4),
                    unit=unit,
                    period=prior[0],
                    raw=f"{_fmt(prior[1])} {units}".strip(),
                    context=truncate(lines[3], 300),
                )
            )

        return RawDoc(
            source=self.name,
            external_id=f"fred/{series_id}",
            title=f"FRED: {label} ({series_id})",
            text=truncate(text, self.config.max_chars_per_doc),
            url=payload.get("source_url") or f"https://fred.stlouisfed.org/series/{series_id}",
            published_at=latest_date,
            kind=str(self.param("kind", "macro_series")),
            metadata={
                "series_id": series_id,
                "units": units,
                "frequency": payload.get("frequency") or "",
                "seasonal_adjustment": payload.get("seasonal_adjustment") or "",
                "latest_date": latest_date,
                "latest_value": latest_value,
                "year_ago_date": prior[0] if prior else "",
                "year_ago_value": prior[1] if prior else None,
                "observations": len(observations),
                "offline_fixture": bool(payload.get("offline_fixture")),
                "theme": SERIES_THEMES.get(series_id, ""),
            },
            tags=["public", "macro", series_id.lower()],
            metrics=metrics,
        )

    def enrich(self, raw: RawDoc) -> RawDoc:
        theme = SERIES_THEMES.get(str(raw.metadata.get("series_id", "")))
        if theme:
            raw.entities.append(Entity(name=theme, type="theme", salience=3.0))
        return raw
