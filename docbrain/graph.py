"""Knowledge graph construction.

Two kinds of edges, both derived from what is actually in the documents:

* `co_mentions` - two entities appear in the same document. Weight grows with the
  number of shared documents, so a strong edge means "these are consistently
  discussed together" rather than "these appeared once in the same 10-K".
* typed edges - `ticker_of` (ticker -> company) and `subsidiary_of` when a
  crawler supplies explicit relations in document metadata.

Documents are the third node type in the vault: every entity page links to the
documents that mention it, and every document links back. That produces
Obsidian's bidirectional graph without a separate graph database.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

from .store import Store

MAX_PAIRS_PER_DOC = 66  # 12 entities -> at most 66 pairs


def build_relations(store: Store, co_mention_window: int = 12, min_weight: float = 1.0) -> int:
    """Rebuild the whole relations table from doc_entities. Idempotent."""
    pairs: dict[tuple[str, str, str], float] = defaultdict(float)
    evidence: dict[tuple[str, str, str], str] = {}

    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in store.query(
        """SELECT de.doc_id, de.entity_id, de.count, e.type, e.name, e.salience
           FROM doc_entities de JOIN entities e ON e.entity_id = de.entity_id
           ORDER BY de.doc_id, de.count DESC, e.salience DESC"""
    ):
        by_doc[row["doc_id"]].append(row)

    for doc_id, mentions in by_doc.items():
        top = mentions[:co_mention_window]
        # Ticker <-> company edges are stronger evidence than plain co-mention.
        tickers = [m for m in top if m["type"] == "ticker"]
        companies = [m for m in top if m["type"] == "company"]
        for ticker in tickers:
            for company in companies:
                key = _ordered(ticker["entity_id"], company["entity_id"], "ticker_of")
                pairs[key] += 2.0
                evidence.setdefault(key, doc_id)
        for left, right in combinations(top, 2):
            if {left["type"], right["type"]} == {"ticker", "company"}:
                continue  # already represented by the typed edge
            key = _ordered(left["entity_id"], right["entity_id"], "co_mentions")
            pairs[key] += 1.0
            evidence.setdefault(key, doc_id)

    relations = [
        (src, dst, kind, weight, evidence.get((src, dst, kind)))
        for (src, dst, kind), weight in pairs.items()
        if weight >= min_weight
    ]
    return store.replace_relations(relations)


def _ordered(a: str, b: str, kind: str) -> tuple[str, str, str]:
    if kind == "ticker_of":
        # Keep the ticker as src for predictable traversal direction.
        if a.startswith("ticker:"):
            return a, b, kind
        return b, a, kind
    return (a, b, kind) if a <= b else (b, a, kind)


def related_entities(store: Store, entity_id: str, limit: int = 15) -> list[dict[str, Any]]:
    """Entities most strongly associated with this one, with shared-doc count."""
    rows = store.neighbors(entity_id, limit=limit)
    seen: set[str] = set()
    out = []
    for row in rows:
        if row["entity_id"] in seen:
            continue
        seen.add(row["entity_id"])
        out.append(row)
    return out


def shared_documents(store: Store, left_id: str, right_id: str) -> list[dict[str, Any]]:
    return store.query(
        """SELECT d.doc_id, d.title, d.source, d.published_at FROM documents d
           WHERE d.doc_id IN (SELECT doc_id FROM doc_entities WHERE entity_id = ?)
             AND d.doc_id IN (SELECT doc_id FROM doc_entities WHERE entity_id = ?)
           ORDER BY COALESCE(d.published_at, d.updated_at) DESC""",
        (left_id, right_id),
    )


def graph_summary(store: Store) -> dict[str, Any]:
    by_type = store.entity_counts_by_type()
    top = store.entities(limit=8, min_docs=2)
    return {
        "nodes": sum(by_type.values()),
        "edges": store.count_relations(),
        "by_type": by_type,
        "hubs": [{"name": e["name"], "type": e["type"], "docs": e["doc_count"]} for e in top],
    }

