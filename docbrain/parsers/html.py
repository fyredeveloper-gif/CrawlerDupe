"""HTML -> clean text.

Not a full readability implementation, but enough for filings, article dumps and
RSS pages: drop chrome, keep tables as pipe rows (so financial tables survive),
and fall back to the densest content block when there is no <article>/<main>.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from .base import ParsedText, _finish

_DROP = [
    "script", "style", "noscript", "svg", "form", "iframe", "nav", "footer",
    "header", "aside", "button", "input", "select", "template", "canvas",
]
_BOILERPLATE_RE = re.compile(
    r"(cookie|newsletter|subscribe|sign[ -]?in|advert|promo|share this|related articles"
    r"|accept all|privacy policy|terms of service|skip to content|menu)",
    re.I,
)
_BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "br", "li", "tr", "h1", "h2", "h3",
    "h4", "h5", "h6", "blockquote", "pre", "td", "th", "dt", "dd",
}


def table_to_text(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n" + "\n".join(rows) + "\n"


def _best_block(soup: BeautifulSoup) -> Tag:
    """Pick the element with the most paragraph text (readability-lite)."""
    best, best_score = soup.body or soup, 0.0
    for candidate in (soup.body or soup).find_all(["div", "section", "td", "article"], limit=400):
        if candidate.find(["div", "section", "article"]):
            continue  # prefer leaf-ish blocks
        score = sum(len(p.get_text(" ", strip=True)) for p in candidate.find_all("p"))
        score += len(candidate.get_text(" ", strip=True)) * 0.1
        if score > best_score:
            best, best_score = candidate, score
    return best


def _strip_repeated_chrome(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(["div", "section", "ul", "p"], limit=300):
        text = tag.get_text(" ", strip=True)
        if not text:
            tag.decompose()
            continue
        if len(text) < 90 and _BOILERPLATE_RE.search(text):
            tag.decompose()


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_DROP):
        tag.decompose()
    for tag in soup.find_all(attrs={"aria-hidden": "true"}):
        tag.decompose()
    _strip_repeated_chrome(soup)

    # Preserve tables before get_text flattens them into one long line.
    for table in soup.find_all("table"):
        table.replace_with(NavigableString(table_to_text(table)))

    root = (
        soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.find(id=re.compile(r"(content|main|article|post)", re.I))
        or _best_block(soup)
    )

    # Explicit newlines at block boundaries, spaces elsewhere.
    for tag in root.find_all(_BLOCK_TAGS):
        tag.insert_after(NavigableString("\n"))
        if tag.name in {"p", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote"}:
            tag.insert_before(NavigableString("\n"))

    text = root.get_text(" ")
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def _published_at(soup: BeautifulSoup) -> str:
    keys = (
        "article:published_time", "datePublished", "date", "pubdate", "publish-date",
        "dc.date", "dc.date.issued", "sailthru.date",
    )
    for key in keys:
        tag = soup.find("meta", attrs={"property": key}) or soup.find("meta", attrs={"name": key})
        if tag and tag.get("content"):
            return str(tag["content"]).strip()
    time_tag = soup.find("time")
    if time_tag:
        return str(time_tag.get("datetime") or time_tag.get_text(strip=True)).strip()
    return ""


def parse_html(data: bytes | str, max_chars: int = 400_000, name: str = "page.html") -> ParsedText:
    if isinstance(data, bytes):
        html = data.decode("utf-8", errors="replace")
    else:
        html = data
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(" ", strip=True)
    published = _published_at(soup)
    text, truncated = _finish(html_to_text(html), max_chars)
    return ParsedText(
        text=text,
        title=title,
        truncated=truncated,
        metadata={"parser": "html", "published": published},
    )
