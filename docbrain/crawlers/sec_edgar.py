"""SEC EDGAR crawler (10-K, 10-Q, 8-K).

Two discovery modes, usable together:

* **ticker list** - resolves CIKs, reads `data.sec.gov/submissions/CIK##########.json`
  and follows the primary document of recent filings.
* **full-text query** - EDGAR's full-text search API (`efts.sec.gov`), which
  covers filings from 2001 onward.

EDGAR requires a descriptive User-Agent; set `http.sec_user_agent` in
config/settings.toml (e.g. "Jane Doe research jane@example.com"). Requests are
throttled below EDGAR's 10/second limit.

`offline = true` reads local fixtures from `offline_dir` instead, so the demo and
tests run without network access.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

from ..models import RawDoc
from ..parsers.html import parse_html
from ..utils import normalize_text
from .base import BaseCrawler

FORM_KINDS = {"10-K": "sec_10k", "10-K/A": "sec_10k", "10-Q": "sec_10q", "10-Q/A": "sec_10q",
              "8-K": "sec_8k", "8-K/A": "sec_8k"}

ITEM_LABELS = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of a Direct Financial Obligation",
    "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments",
    "3.01": "Notice of Delisting or Failure to Satisfy a Listing Rule",
    "4.01": "Changes in Registrant's Certifying Accountant",
    "5.01": "Changes in Control of Registrant",
    "5.02": "Departure or Appointment of Directors or Officers",
    "5.03": "Amendments to Articles of Incorporation or Bylaws",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
    "9.01": "Financial Statements and Exhibits",
}

_FIXTURE_RE = re.compile(
    r"^(?P<ticker>[A-Z][A-Z0-9.\-]{0,5})[_\- ](?P<form>10-K|10-Q|8-K)(?:[_\- ](?P<date>\d{4}-\d{2}-\d{2}))?",
    re.I,
)


class SECEdgarCrawler(BaseCrawler):
    name = "sec_edgar"
    description = "Crawl public SEC filings (10-K, 10-Q, 8-K) by ticker or full-text query."
    defaults = {
        "tickers": [],
        "query": "",
        "forms": ["10-K", "10-Q", "8-K"],
        "limit": 5,
        "start_date": "",
        "end_date": "",
        "offline": False,
        "offline_dir": "samples/sec",
        "max_filings": 20,
    }

    # -- config -----------------------------------------------------------
    def _sec_headers(self) -> dict[str, str]:
        agent = str(self.config.get("http", {}).get("sec_user_agent") or "").strip()
        if not agent:
            agent = str(self.config.get("http", {}).get("user_agent") or "docbrain/0.1")
            self.log.warning(
                "http.sec_user_agent is not set; SEC may reject requests. "
                "Set it to 'Your Name your@email.com' in config/settings.toml."
            )
        return {"User-Agent": agent, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}

    def _fetch_sec(self, url: str, host: str = "www.sec.gov") -> Any:
        headers = self._sec_headers()
        headers["Host"] = host
        return self.fetch(url, headers=headers)

    def _cache_json(self, name: str, url: str, host: str, ttl_hours: int = 24) -> dict[str, Any]:
        cache_file = self.ctx.cache_dir / "sec" / f"{name}.json"
        if cache_file.exists():
            age = time.time() - cache_file.stat().st_mtime
            if age < ttl_hours * 3600:
                try:
                    return json.loads(cache_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass
        payload = self._fetch_sec(url, host=host).json()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    # -- crawl ------------------------------------------------------------
    def crawl(self) -> Iterator[RawDoc]:
        if self.param("offline", False):
            yield from self._crawl_offline()
            return

        limit = int(self.param("limit", 5))
        forms = [f.upper() for f in (self.param("forms") or ["10-K"])]
        targets: list[dict[str, Any]] = []
        seen: set[str] = set()

        for ticker in self.param("tickers") or []:
            try:
                for filing in self._ticker_filings(str(ticker), forms, limit):
                    if filing["accession"] in seen:
                        continue
                    seen.add(filing["accession"])
                    targets.append(filing)
            except Exception as exc:
                self.log.warning("EDGAR ticker %s failed: %s", ticker, exc)

        query = str(self.param("query") or "").strip()
        if query:
            try:
                for filing in self._full_text_search(query, forms, limit):
                    if filing["accession"] in seen:
                        continue
                    seen.add(filing["accession"])
                    targets.append(filing)
            except Exception as exc:
                self.log.warning("EDGAR full-text search failed: %s", exc)

        max_filings = int(self.param("max_filings", 20))
        for filing in targets[:max_filings]:
            try:
                doc = self._filing_document(filing)
            except Exception as exc:
                self.log.warning("could not ingest %s: %s", filing.get("url"), exc)
                continue
            if doc.text.strip():
                yield doc

    # -- discovery: tickers ----------------------------------------------
    def _ticker_map(self) -> dict[str, dict[str, Any]]:
        payload = self._cache_json(
            "company_tickers", "https://www.sec.gov/files/company_tickers.json", "www.sec.gov"
        )
        out = {}
        for row in payload.values():
            ticker = str(row.get("ticker", "")).upper()
            if ticker:
                out[ticker] = row
        return out

    def _ticker_filings(self, ticker: str, forms: list[str], limit: int) -> list[dict[str, Any]]:
        tickers = self._ticker_map()
        row = tickers.get(ticker.upper())
        if not row:
            self.log.warning("unknown SEC ticker: %s", ticker)
            return []
        cik = int(row["cik_str"])
        company = row.get("title") or ticker
        submissions = self._cache_json(
            f"submissions_{cik:010d}",
            f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
            "data.sec.gov",
        )
        recent = submissions.get("filings", {}).get("recent", {})
        n = len(recent.get("form", []))
        out = []
        for i in range(n):
            form = str(recent["form"][i])
            if form not in forms:
                continue
            accession = recent["accessionNumber"][i]
            primary = recent["primaryDocument"][i] or ""
            filing_date = recent["filingDate"][i]
            items = recent.get("items", [""] * n)[i] if recent.get("items") else ""
            period = recent.get("reportDate", [""] * n)[i] if recent.get("reportDate") else ""
            url = self._archive_url(cik, accession, primary)
            out.append(
                {
                    "ticker": ticker.upper(),
                    "company": company,
                    "cik": cik,
                    "form": form,
                    "accession": accession,
                    "filing_date": filing_date,
                    "period": period,
                    "items": items,
                    "primary_document": primary,
                    "url": url,
                }
            )
            if len(out) >= limit:
                break
        return out

    def _archive_url(self, cik: int, accession: str, primary: str) -> str:
        nodash = accession.replace("-", "")
        if primary:
            return f"https://www.sec.gov/Archives/edgar/data/{cik}/{nodash}/{primary}"
        return f"https://www.sec.gov/Archives/edgar/data/{cik}/{nodash}/{accession}-index.htm"

    # -- discovery: full text ---------------------------------------------
    def _full_text_search(self, query: str, forms: list[str], limit: int) -> list[dict[str, Any]]:
        base = "https://efts.sec.gov/LATEST/search-index?q=" + quote(f'"{query}"')
        params = ["&forms=" + quote(",".join(forms))]
        start, end = self.param("start_date"), self.param("end_date")
        if start and end:
            params.append(f"&dateRange=custom&startdt={start}&enddt={end}")
        url = base + "".join(params)
        headers = self._sec_headers()
        headers.pop("Host", None)
        payload = self.fetch(url, headers=headers).json()
        hits = payload.get("hits", {}).get("hits", [])
        out = []
        for hit in hits[:limit]:
            source = hit.get("_source", {})
            hit_id = hit.get("_id", "")
            accession, _, filename = hit_id.partition(":")
            display = (source.get("display_names") or [""])[0]
            cik_match = re.search(r"CIK\s*(\d+)", display)
            cik = int(cik_match.group(1)) if cik_match else 0
            form = source.get("form_type") or (forms[0] if forms else "10-K")
            out.append(
                {
                    "ticker": "",
                    "company": display.split("  ")[0] or display,
                    "cik": cik,
                    "form": form,
                    "accession": accession,
                    "filing_date": source.get("file_date") or "",
                    "period": source.get("period_ending") or "",
                    "items": "",
                    "primary_document": filename,
                    "url": self._archive_url(cik, accession, filename) if cik and accession else "",
                }
            )
        return [f for f in out if f["url"]]

    # -- conversion -------------------------------------------------------
    def _filing_document(self, filing: dict[str, Any]) -> RawDoc:
        url = filing["url"]
        headers = self._sec_headers()
        html = self._fetch_sec(url, host="www.sec.gov").text
        parsed = parse_html(html, max_chars=self.config.max_chars_per_doc)
        text = normalize_text(parsed.text)
        sections = self._sections(text)
        form = filing.get("form", "")
        kind = FORM_KINDS.get(form, "sec_filing")
        title = self._filing_title(filing, parsed.title)
        items = filing.get("items") or ""
        metadata = {
            "form": form,
            "accession": filing.get("accession"),
            "cik": filing.get("cik"),
            "company": filing.get("company"),
            "ticker": filing.get("ticker"),
            "period": filing.get("period"),
            "filing_date": filing.get("filing_date"),
            "items": items,
            "item_labels": [ITEM_LABELS.get(code.strip(), code.strip()) for code in items.split(",") if code.strip()],
            "sections": sections,
            "parser": "html",
            "truncated": parsed.truncated,
        }
        doc = RawDoc(
            source=self.name,
            external_id=filing.get("accession") or url,
            title=title,
            text=text,
            url=url,
            published_at=filing.get("filing_date") or None,
            kind=kind,
            metadata=metadata,
            tags=["public", form.lower().replace("/", "-")],
        )
        return self.enrich(doc)

    def _filing_title(self, filing: dict[str, Any], html_title: str) -> str:
        company = filing.get("company") or filing.get("ticker") or "Filing"
        company = re.sub(r"\s{2,}.*$", "", str(company)).strip()
        period = filing.get("period") or filing.get("filing_date") or ""
        form = filing.get("form") or "filing"
        if company and period:
            return f"{company} {form} ({period})"
        return html_title or f"{company} {form}"

    def _sections(self, text: str, limit: int = 14) -> list[str]:
        found = re.findall(r"\bItem\s+\d{1,2}[A-Z]?\.?\s+[A-Z][A-Za-z ,&\-]{3,70}", text)
        cleaned: list[str] = []
        for heading in found:
            heading = re.sub(r"\s+", " ", heading).strip()
            if heading not in cleaned:
                cleaned.append(heading)
            if len(cleaned) >= limit:
                break
        return cleaned

    def enrich(self, raw: RawDoc) -> RawDoc:
        """Attach company/ticker entities directly from filing metadata."""
        from ..models import Entity

        meta = raw.metadata
        if meta.get("company"):
            raw.entities.append(Entity(name=str(meta["company"]), type="company", salience=4.0))
            raw.metadata.setdefault("companies", [meta["company"]])
        if meta.get("ticker"):
            raw.entities.append(
                Entity(name=str(meta["ticker"]), type="ticker", salience=4.0,
                       identifiers={"ticker": str(meta["ticker"])})
            )
        if meta.get("cik"):
            raw.metadata.setdefault("cik", meta["cik"])
        return raw

    # -- offline fixtures -------------------------------------------------
    def _crawl_offline(self) -> Iterator[RawDoc]:
        folder = Path(str(self.param("offline_dir", "samples/sec")))
        if not folder.is_absolute():
            folder = self.config.root / folder
        if not folder.exists():
            raise FileNotFoundError(f"offline_dir not found: {folder}")
        forms = {f.upper() for f in (self.param("forms") or [])}
        files = sorted([p for p in folder.iterdir() if p.suffix.lower() in (".htm", ".html", ".txt")])
        count = 0
        for path in files:
            match = _FIXTURE_RE.match(path.stem)
            if not match:
                self.log.debug("fixture name not parseable, ingesting anyway: %s", path.name)
            form = (match.group("form").upper() if match else "10-K")
            if forms and form not in forms:
                continue
            parsed = parse_html(path.read_bytes(), max_chars=self.config.max_chars_per_doc)
            text = normalize_text(parsed.text)
            ticker = (match.group("ticker").upper() if match else "")
            filing_date = (match.group("date") if match and match.group("date") else "")
            company = self._fixture_company(parsed.title, ticker)
            meta = {
                "form": form,
                "ticker": ticker,
                "company": company,
                "filing_date": filing_date,
                "offline_fixture": True,
                "sections": self._sections(text),
                "item_labels": [ITEM_LABELS[c] for c in ("2.02", "8.01") if c in text],
            }
            doc = RawDoc(
                source=self.name,
                external_id=f"offline/{path.name}",
                title=f"{company} {form} ({filing_date})" if filing_date else f"{company} {form}",
                text=text,
                path=str(path),
                published_at=filing_date or None,
                kind=FORM_KINDS.get(form, "sec_filing"),
                metadata=meta,
                tags=["public", "offline-fixture", form.lower()],
            )
            yield self.enrich(doc)
            count += 1
            if count >= int(self.param("max_filings", 20)):
                break

    def _fixture_company(self, title: str, ticker: str) -> str:
        if title:
            cleaned = re.sub(r"\s+(10-K|10-Q|8-K).*$", "", title, flags=re.I).strip()
            if cleaned:
                return cleaned
        return ticker or "Sample Company"
