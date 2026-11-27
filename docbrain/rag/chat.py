"""The natural-language interface over the brain."""

from __future__ import annotations

import time
from typing import Any, Sequence

from ..config import Config, load_config
from ..graph import related_entities, shared_documents
from ..store import Store
from .embeddings import get_embedder
from .index import HybridSearch, dedupe_hits
from .llm import LLMError, get_llm

# Sources that publish public data. Notes/RSS are treated as private research.
PUBLIC_SOURCES = {"sec_edgar", "fred", "earnings_transcripts"}


class BrainChat:
    def __init__(self, config: Config | None = None, store: Store | None = None, llm: Any = None):
        self.config = config or load_config()
        self._owns_store = store is None
        self.store = store or Store(self.config.db_path)
        search_cfg = self.config.get("search", {})
        self.embedder = get_embedder(
            backend=search_cfg.get("embed_backend", "hashing"),
            model=search_cfg.get("embed_model", ""),
            dim=int(search_cfg.get("embed_dim", 512)),
        )
        self.search_engine = HybridSearch(self.store, self.embedder)
        self.llm = llm or get_llm(self.config)

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    # -- search -----------------------------------------------------------
    def search(self, query: str, k: int | None = None, mode: str = "hybrid") -> list:
        k = k or int(self.config.get("search", {}).get("default_k", 8))
        return self.search_engine.search(query, k=k, mode=mode)

    # -- ask --------------------------------------------------------------
    def ask(self, question: str, k: int | None = None, mode: str = "hybrid", use_llm: bool = True) -> Any:
        from ..models import Answer

        started = time.time()
        k = k or int(self.config.get("search", {}).get("default_k", 8))
        hits = dedupe_hits(self.search_engine.search(question, k=k * 2, mode=mode), max_per_doc=2)[:k]

        sources = [
            {
                "index": i + 1,
                "title": hit.title,
                "source": hit.source,
                "kind": hit.kind,
                "published_at": hit.published_at or "",
                "text": hit.text,
                "url": hit.url,
            }
            for i, hit in enumerate(hits)
        ]
        metrics = self._metric_context(question)
        if use_llm:
            try:
                text = self.llm.generate(question, sources, metrics)
            except LLMError as exc:
                text = f"⚠️ {exc}"
        else:
            text = self._plain_context(sources)

        connections = self.connections(question=question, entity_limit=6, per_entity_docs=4)
        return Answer(
            question=question,
            text=text,
            citations=hits,
            connections=connections,
            backend=getattr(self.llm, "name", "extractive"),
            elapsed_ms=int((time.time() - started) * 1000),
        )

    def _plain_context(self, sources: Sequence[dict[str, Any]]) -> str:
        if not sources:
            return "No matching passages found."
        lines = ["**Retrieved passages**", ""]
        for source in sources:
            lines.append(f"**[{source['index']}] {source['title']}** - {source.get('source', '')}")
            lines.append(source["text"][:600] + ("…" if len(source["text"]) > 600 else ""))
            lines.append("")
        return "\n".join(lines)

    def _metric_context(self, question: str) -> list[dict[str, Any]]:
        """Metrics from documents about entities named in the question."""
        entities = self._question_entities(question)
        metrics: list[dict[str, Any]] = []
        seen: set[tuple] = set()
        for entity in entities[:4]:
            rows = self.store.query(
                """SELECT m.*, d.title, d.published_at FROM metrics m
                   JOIN documents d ON d.doc_id = m.doc_id
                   JOIN doc_entities de ON de.doc_id = m.doc_id AND de.entity_id = ?
                   ORDER BY COALESCE(m.period, d.published_at) DESC LIMIT 12""",
                (entity["entity_id"],),
            )
            for row in rows:
                key = (row["name"], row["period"], row["value"])
                if key in seen:
                    continue
                seen.add(key)
                metrics.append(row)

        # Also surface a bare metric name mentioned in the question ("gross margin").
        lowered = question.lower().replace("-", " ")
        for row in self.store.metric_names():
            name = (row["name"] or "").replace("_", " ")
            if name and name in lowered:
                for metric in self.store.metric_series(row["name"], limit=4):
                    key = (metric["name"], metric["period"], metric["value"])
                    if key not in seen:
                        seen.add(key)
                        metrics.append(metric)
        return metrics[:10]

    def _question_entities(self, question: str) -> list[dict[str, Any]]:
        lowered = (question or "").lower()
        matches: list[tuple[int, dict[str, Any]]] = []
        for entity in self.store.entities(limit=400, min_docs=1):
            key = (entity.get("key") or "").lower()
            name = (entity.get("name") or "").lower()
            if len(key) < 3:
                continue
            if key in lowered or (len(name) >= 4 and name in lowered):
                matches.append((entity.get("doc_count", 0), entity))
        matches.sort(key=lambda pair: (-pair[0], pair[1]["name"]))
        return [entity for _, entity in matches[:8]]

    # -- connections ------------------------------------------------------
    def connections(
        self,
        question: str | None = None,
        entity_limit: int = 8,
        per_entity_docs: int = 6,
    ) -> list[dict[str, Any]]:
        """Entities in play, their documents, and whether they bridge public/private data."""
        entities = self._question_entities(question) if question else []
        if not entities:
            entities = self.store.entities(limit=entity_limit, min_docs=2)
        out: list[dict[str, Any]] = []
        for entity in entities[:entity_limit]:
            docs = self.store.entity_documents(entity["entity_id"], limit=per_entity_docs)
            sources = sorted({d["source"] for d in docs})
            public = [d for d in docs if d["source"] in PUBLIC_SOURCES]
            private = [d for d in docs if d["source"] not in PUBLIC_SOURCES]
            out.append(
                {
                    "entity_id": entity["entity_id"],
                    "name": entity["name"],
                    "type": entity["type"],
                    "doc_count": entity.get("doc_count", len(docs)),
                    "sources": sources,
                    "bridges_public_private": bool(public and private),
                    "documents": docs,
                    "related": [
                        {"name": rel["name"], "type": rel["type"], "weight": rel["weight"]}
                        for rel in related_entities(self.store, entity["entity_id"], limit=5)
                    ],
                }
            )
        return out

    def explain_connection(self, left: str, right: str) -> dict[str, Any]:
        left_entity = self.store.resolve_entity(left)
        right_entity = self.store.resolve_entity(right)
        if not left_entity or not right_entity:
            missing = left if not left_entity else right
            return {"error": f"Entity not found in the brain: {missing}"}
        shared = shared_documents(self.store, left_entity["entity_id"], right_entity["entity_id"])
        return {
            "left": {"name": left_entity["name"], "type": left_entity["type"], "id": left_entity["entity_id"]},
            "right": {"name": right_entity["name"], "type": right_entity["type"], "id": right_entity["entity_id"]},
            "shared_documents": shared,
            "related": [
                r for r in related_entities(self.store, left_entity["entity_id"], limit=10)
                if r["entity_id"] == right_entity["entity_id"]
            ],
        }

    def entity_report(self, name: str) -> dict[str, Any]:
        entity = self.store.resolve_entity(name)
        if not entity:
            return {"error": f"No entity matching {name!r}"}
        docs = self.store.entity_documents(entity["entity_id"], limit=50)
        metrics = self.store.query(
            """SELECT m.*, d.title, d.published_at FROM metrics m
               JOIN documents d ON d.doc_id = m.doc_id
               JOIN doc_entities de ON de.doc_id = m.doc_id AND de.entity_id = ?
               ORDER BY COALESCE(m.period, d.published_at) DESC LIMIT 40""",
            (entity["entity_id"],),
        )
        return {
            "entity": entity,
            "documents": docs,
            "metrics": metrics,
            "related": related_entities(self.store, entity["entity_id"], limit=15),
            "sources": sorted({d["source"] for d in docs}),
        }

    # -- discovery --------------------------------------------------------
    def bridges(self, limit: int = 20) -> list[dict[str, Any]]:
        """Entities that appear in both public sources and private research."""
        public = sorted(PUBLIC_SOURCES)
        placeholders = ",".join("?" for _ in public)
        rows = self.store.query(
            f"""SELECT e.entity_id, e.name, e.type, e.doc_count,
                       GROUP_CONCAT(DISTINCT d.source) AS sources
                FROM entities e
                JOIN doc_entities de ON de.entity_id = e.entity_id
                JOIN documents d ON d.doc_id = de.doc_id
                GROUP BY e.entity_id
                HAVING SUM(CASE WHEN d.source IN ({placeholders}) THEN 1 ELSE 0 END) > 0
                   AND SUM(CASE WHEN d.source NOT IN ({placeholders}) THEN 1 ELSE 0 END) > 0
                ORDER BY e.doc_count DESC LIMIT ?""",
            (*public, *public, limit),
        )
        for row in rows:
            row["sources"] = sorted((row.get("sources") or "").split(","))
        return rows
