"""Entity extraction.

Rule-based on purpose: it runs offline, needs no model download, is auditable,
and can be tuned per domain. Crawlers may add entities directly, and previously
ingested entities are re-recognized through the `known_entities` map so that a
bare "Apple" in a private note links to Apple Inc. from a 10-K.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Mapping

from ..models import Entity
from ..utils import name_key

TYPE_WEIGHT = {
    "company": 3.0,
    "ticker": 2.6,
    "person": 1.8,
    "product": 1.6,
    "theme": 1.3,
    "location": 1.0,
    "other": 0.8,
}

_LEGAL = (
    "Inc", "Inc.", "Incorporated", "Corp", "Corp.", "Corporation", "Company", "Co",
    "Co.", "Ltd", "Ltd.", "Limited", "LLC", "L.L.C.", "PLC", "plc", "Group",
    "Holdings", "Partners", "L.P.",
)
_SUFFIX_RE = re.compile(r"\b(" + "|".join(re.escape(s) for s in sorted(_LEGAL, key=len, reverse=True)) + r")\b")
_TOKEN_RE = re.compile(r"[A-Za-z][\w&'’.\-]*")
_STOP_COMPANY = {
    "the", "this", "that", "these", "those", "our", "its", "their", "for", "and",
    "with", "new", "other", "such", "any", "all", "each", "which", "including",
    "according", "based", "registered", "filed", "annual", "quarterly", "current",
    "report", "form", "item", "united", "states", "securities", "exchange",
    "commission", "act", "section", "fiscal", "year", "quarter", "ended",
    "financial", "statements", "notes", "table", "contents", "risk", "factors",
    "management", "discussion", "analysis", "common", "stock", "shares", "class",
    "series", "preferred", "warrant", "warrants", "senior", "notes", "debt",
    "pursuant", "registrant", "subsidiary", "affiliate", "board", "directors",
    "business", "item", "part", "exhibit", "signature", "signatures", "overview",
    "general", "legal", "properties", "directors", "executive", "compensation",
    "security", "ownership", "description", "quantitative", "qualitative", "disclosures",
    "controls", "procedures", "principal", "accountant", "fees", "consolidated",
    "balance", "income", "operations", "cash", "flows", "equity", "total", "net",
    "gross", "operating", "free", "adjusted", "diluted", "basic", "prior", "three",
    "nine", "six", "months", "increase", "decrease", "percent", "million", "billion",
    "approximately", "respectively", "strategy", "outlook", "trends", "products",
    "services", "markets", "competition", "employees", "employee", "capital",
    "company", "issuer", "ticker",
}
_CONNECTORS = {"of", "de", "del", "la", "van", "von", "&"}

_PERSON_AFTER_ROLE = re.compile(
    r"(?:Chief Executive Officer|Chief Financial Officer|Chief Operating Officer"
    r"|Chief Technology Officer|CEO|CFO|COO|CTO|Chairman|Chairwoman|President|Founder"
    r"|Co-Founder|Managing Director)[,\s:-]{0,8}"
    r"((?:Mr\.|Ms\.|Mrs\.|Dr\.)?\s?[A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+)"
)
_PERSON_BEFORE_ROLE = re.compile(
    r"\b((?:[A-Z][a-z]+\s){1,2}[A-Z][a-z]+),?\s+(?:the\s+)?(?:CEO|CFO|COO|CTO|chairman"
    r"|chairwoman|president|founder|co-founder|managing director|director)\b"
)
_PERSON_STOP = {
    "United", "States", "Federal", "Reserve", "Securities", "Exchange", "Commission",
    "New", "York", "Wall", "Street", "Chief", "Executive", "Officer", "Financial",
    "Board", "Directors", "Annual", "Report", "Global", "American", "National",
}

# (regex, canonical name). Case-insensitive unless flagged with (?-i).
THEME_PATTERNS: list[tuple[str, str]] = [
    (r"\bartificial intelligence\b|\bmachine learning\b|\bdeep learning\b", "Artificial Intelligence"),
    (r"\bgenerative ai\b|\bgenai\b|\bgen ai\b", "Generative AI"),
    (r"(?-i:\bAI\b)|\blarge language models?\b|\bLLMs?\b", "AI Models"),
    (r"\bcloud computing\b|\bpublic cloud\b|\bhyperscaler", "Cloud Computing"),
    (r"\bsemiconductors?\b|\bchips?\b|\bfoundr(y|ies)\b|\blithography\b", "Semiconductors"),
    (r"\bdata cent(er|re)s?\b", "Data Centers"),
    (r"\bcybersecurity\b|\bsecurity software\b|\bzero trust\b", "Cybersecurity"),
    (r"\brenewable energy\b|\bsolar\b|\bwind power\b|\bclean energy\b", "Renewable Energy"),
    (r"\belectric vehicles?\b|\bEVs?\b", "Electric Vehicles"),
    (r"\bbattery\b|\benergy storage\b|\blithium\b", "Energy Storage"),
    (r"\bbiotech(nology)?\b|\bclinical trials?\b|\bFDA approval\b", "Biotech"),
    (r"\bsaas\b|\bsubscription revenue\b|\bsoftware as a service\b", "SaaS"),
    (r"\bsupply chain\b|\bsupplier concentration\b|\bshortages?\b", "Supply Chain"),
    (r"\binflation\b|\binterest rates?\b|\bmonetary policy\b", "Macro Rates"),
    (r"\brecession\b|\bsoft landing\b|\bGDP growth\b", "Macro Cycle"),
    (r"\bgross domestic product\b|\bGDP\b", "Economic Growth"),
    (r"\bconsumer price index\b|\bCPI\b", "Inflation"),
    (r"\bfederal funds rate\b|\bpolicy rate\b|\bfed funds\b", "Macro Rates"),
    (r"\bunemployment rate\b|\bjobless claims\b|\bnonfarm payrolls\b", "Labor Market"),
    (r"\bshare repurchases?\b|\bbuybacks?\b", "Capital Returns"),
    (r"\bdividends?\b", "Dividends"),
    (r"\bmergers? and acquisitions?\b|\bM&A\b", "M&A"),
    (r"\bregulat(ion|ory)\b|\bantitrust\b|\bcompliance\b", "Regulation"),
    (r"\btariffs?\b|\btrade policy\b|\bexport controls?\b", "Trade Policy"),
    (r"\bservices? revenue\b|\bmanaged services\b", "Services Revenue"),
    (r"\bdigital advertising\b|\badvertising revenue\b", "Digital Advertising"),
    (r"\bstreaming\b|\bsubscribers?\b", "Streaming"),
    (r"\bgaming\b|\bvideo games?\b", "Gaming"),
    (r"\bdefense\b|\baerospace\b|\bgovernment contracts?\b", "Defense & Aerospace"),
]
_THEME_RES = [(re.compile(p, re.I), name) for p, name in THEME_PATTERNS]

LOCATIONS = [
    "United States", "China", "Taiwan", "Japan", "South Korea", "Germany", "France",
    "United Kingdom", "India", "Canada", "Mexico", "Brazil", "Australia", "Singapore",
    "Netherlands", "Ireland", "Switzerland", "Israel", "Saudi Arabia", "United Arab Emirates",
    "Vietnam", "Indonesia", "Thailand", "Poland", "Spain", "Italy", "Sweden", "Norway",
    "California", "Texas", "New York", "Florida", "Washington", "Massachusetts",
    "Illinois", "Ohio", "Arizona", "Nevada", "Colorado", "Georgia", "Virginia",
    "Silicon Valley", "Wall Street", "Europe", "Asia", "Latin America", "Middle East",
]
_LOCATION_RE = re.compile(r"\b(" + "|".join(sorted(LOCATIONS, key=len, reverse=True)) + r")\b")

_TICKER_CTX_RE = re.compile(
    r"(?:\$|NASDAQ:|NYSE:|NYSE American:|AMEX:|TSX:|LSE:|OTC:)\s?([A-Z]{1,5})\b"
)
_BARE_UPPER_RE = re.compile(r"\b([A-Z]{2,5})\b")
_UPPER_STOP = {
    "THE", "AND", "FOR", "INC", "CORP", "CEO", "CFO", "COO", "CTO", "SEC", "FBI",
    "USA", "USD", "EPS", "IPO", "AI", "IT", "US", "UK", "EU", "GDP", "R&D", "GAAP",
    "NYSE", "NASDAQ", "ETF", "YOY", "QOQ", "ARR", "RPO", "SaaS", "API", "PDF", "LLC",
    "PLC", "LTD", "FTC", "DOJ", "FDA", "IRS", "HTML", "HTTP", "HTTPS", "N/A",
}

_CIK_RE = re.compile(r"\(?\bCIK[:\s#]*0*(\d{4,10})\b\)?", re.I)


def _company_candidates(text: str) -> Iterable[str]:
    for match in _SUFFIX_RE.finditer(text):
        suffix = match.group(1)
        left = text[max(0, match.start() - 80): match.start()]
        tokens = _TOKEN_RE.findall(left)
        acc: list[str] = []
        for token in reversed(tokens):
            if token in _CONNECTORS and acc:
                acc.insert(0, token)
                continue
            if not token[0].isupper() or len(token) < 2:
                break
            if token.lower().strip(".") in _STOP_COMPANY:
                break
            acc.insert(0, token)
            if len(acc) >= 4:
                break
        if not acc:
            continue
        name = " ".join(acc + [suffix])
        if len(name) < 4 or len(name) > 70:
            continue
        if any(tok.lower().strip(".") in _STOP_COMPANY for tok in acc):
            continue
        yield name


def _add(bucket: dict[str, Entity], entity: Entity) -> None:
    existing = bucket.get(entity.entity_id)
    if existing:
        existing.count += entity.count
        existing.salience = max(existing.salience, entity.salience)
        existing.identifiers.update({k: v for k, v in entity.identifiers.items() if v})
        if entity.type == "company" and len(entity.name) > len(existing.name):
            existing.name = entity.name
    else:
        bucket[entity.entity_id] = entity


def extract_entities(
    text: str,
    max_entities: int = 40,
    known_entities: Mapping[str, tuple[str, str]] | None = None,
    watchlist_tickers: Iterable[str] | None = None,
    extra_companies: Iterable[str] | None = None,
) -> list[Entity]:
    """Extract companies, tickers, people, themes and locations from text.

    known_entities: name_key -> (display_name, type) from the existing brain.
    """
    if not text:
        return []
    bucket: dict[str, Entity] = {}
    upper = text.upper()
    known_tickers = {t.upper() for t in (watchlist_tickers or []) if t}

    for name in _company_candidates(text):
        weight = TYPE_WEIGHT["company"]
        _add(bucket, Entity(name=name, type="company", salience=weight))

    for name in extra_companies or []:
        if name and len(name) > 2:
            _add(bucket, Entity(name=name, type="company", salience=TYPE_WEIGHT["company"] * 1.2))

    if known_entities:
        for key, (display, etype) in known_entities.items():
            if len(key) < 4 or etype not in ("company", "person", "product"):
                continue
            pattern = r"\b" + re.escape(key) + r"(?:,?\s+(?:inc|corp|corporation|co|ltd|llc|plc))?\.?\b"
            if re.search(pattern, text, re.I):
                _add(bucket, Entity(name=display, type=etype, salience=TYPE_WEIGHT.get(etype, 1.0)))

    for match in _TICKER_CTX_RE.finditer(text):
        symbol = match.group(1)
        if symbol in _UPPER_STOP:
            continue
        _add(
            bucket,
            Entity(name=symbol, type="ticker", salience=TYPE_WEIGHT["ticker"] * 1.4,
                   identifiers={"ticker": symbol}),
        )

    if known_tickers:
        for match in _BARE_UPPER_RE.finditer(text):
            symbol = match.group(1)
            if symbol in known_tickers:
                _add(bucket, Entity(name=symbol, type="ticker", salience=TYPE_WEIGHT["ticker"],
                                    identifiers={"ticker": symbol}))

    for match in _PERSON_AFTER_ROLE.finditer(text):
        name = re.sub(r"^(?:Mr\.|Ms\.|Mrs\.|Dr\.)\s*", "", match.group(1)).strip()
        words = name.split()
        if len(words) >= 2 and not any(w in _PERSON_STOP for w in words):
            _add(bucket, Entity(name=name, type="person", salience=TYPE_WEIGHT["person"]))
    for match in _PERSON_BEFORE_ROLE.finditer(text):
        name = match.group(1).strip()
        words = name.split()
        if len(words) >= 2 and not any(w in _PERSON_STOP for w in words):
            _add(bucket, Entity(name=name, type="person", salience=TYPE_WEIGHT["person"]))

    for regex, canonical in _THEME_RES:
        hits = len(regex.findall(text))
        if hits:
            _add(bucket, Entity(name=canonical, type="theme",
                                count=hits, salience=TYPE_WEIGHT["theme"]))

    for match in _LOCATION_RE.finditer(text):
        _add(bucket, Entity(name=match.group(1), type="location", salience=TYPE_WEIGHT["location"]))

    for match in _CIK_RE.finditer(text):
        _add(bucket, Entity(name=f"CIK {match.group(1)}", type="other", salience=1.0,
                            identifiers={"cik": match.group(1)}))

    # Recount for real: the passes above only flag presence.
    for entity in bucket.values():
        if entity.type == "ticker":
            occurrences = len(re.findall(rf"\b{re.escape(entity.name)}\b", upper))
        elif entity.type == "theme":
            occurrences = entity.count
        else:
            occurrences = len(re.findall(re.escape(entity.name), text, re.I))
        occurrences = max(1, occurrences)
        entity.count = occurrences
        entity.salience = round(TYPE_WEIGHT.get(entity.type, 0.8) * (1 + math.log10(occurrences)), 3)

    entities = sorted(bucket.values(), key=lambda e: (-e.salience, -e.count, e.name))
    return entities[:max_entities]

