"""Ingestion pipeline.

    crawler.crawl() -> RawDoc
      -> normalize + truncate
      -> crawler.enrich()          (source-specific entities/metrics)
      -> generic entity + metric extraction
      -> chunk + embed
      -> SQLite (documents, chunks, FTS, entities, metrics)
      -> relation rebuild
      -> Obsidian notes for touched documents and entities

Each stage is a single function so a crawler cannot corrupt the brain: a failure
is counted per document and the run continues.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import Config, load_config
from .crawlers import CrawlContext, build_crawler, discover_crawlers
from .crawlers.local_folder import LocalFolderCrawler
from .extract.entities import extract_entities
from .extract.metrics import extract_metrics
from .graph import build_relations
from .models import Document, Entity, Metric, RawDoc, RunReport
from .rag.embeddings import get_embedder
from .rag.index import chunk_document
from .store import Store
from .utils import content_hash, normalize_text, truncate, word_count
from .vault import VaultWriter


def setup_logging(verbose: bool = False, quiet: bool = False) -> logging.Logger:
    logger = logging.getLogger("docbrain")
    if logger.handlers:
        return logger
    level = logging.DEBUG if verbose else (logging.ERROR if quiet else logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def merge_entities(groups: Iterable[Iterable[Entity]], max_entities: int = 60) -> list[Entity]:
    merged: dict[str, Entity] = {}
    for group in groups:
        for entity in group:
            if not entity or not entity.name.strip():
                continue
            existing = merged.get(entity.entity_id)
            if existing:
                existing.merge(entity)
            else:
                merged[entity.entity_id] = Entity(
                    name=entity.name,
                    type=entity.type,
                    count=entity.count,
                    salience=entity.salience,
                    identifiers=dict(entity.identifiers),
                )
    return sorted(merged.values(), key=lambda e: (-e.salience, -e.count))[:max_entities]


def merge_metrics(groups: Iterable[Iterable[Metric]], max_metrics: int = 80) -> list[Metric]:
    merged: dict[tuple, Metric] = {}
    for group in groups:
        for metric in group:
            if not metric or metric.value is None:
                continue
            key = metric.key()
            existing = merged.get(key)
            if existing is None or len(metric.context) > len(existing.context):
                merged[key] = metric
    return list(merged.values())[:max_metrics]


class Pipeline:
    def __init__(self, config: Config | None = None, store: Store | None = None,
                 logger: logging.Logger | None = None):
        self.config = config or load_config()
        self.config.ensure_dirs()
        self._owns_store = store is None
        self.store = store or Store(self.config.db_path)
        self.log = logger or setup_logging()
        search_cfg = self.config.get("search", {})
        self.embedder = get_embedder(
            backend=search_cfg.get("embed_backend", "hashing"),
            model=search_cfg.get("embed_model", ""),
            dim=int(search_cfg.get("embed_dim", 512)),
        )
        self.ctx = CrawlContext(config=self.config, store=self.store, logger=self.log)
        self.vault = VaultWriter(self.config, self.store)
        extract_cfg = self.config.get("extract", {})
        self.max_entities = int(extract_cfg.get("max_entities_per_doc", 40))
        self.co_mention_window = int(extract_cfg.get("co_mention_window", 12))
        self.watchlist = list(extract_cfg.get("watchlist_tickers", []) or [])
        self._known_entities = self.store.known_entity_map()
        self._processed = 0

    def close(self) -> None:
        self.ctx.close()
        if self._owns_store:
            self.store.close()

    # -- crawl ------------------------------------------------------------
    def run(
        self,
        crawler_names: Sequence[str] | None = None,
        limit: int | None = None,
        force: bool = False,
        rebuild: bool = True,
        write_vault: bool = True,
    ) -> list[RunReport]:
        configs = self.config.crawler_configs()
        available = discover_crawlers(self.config, self.log)
        selected = self._select(crawler_names, configs, available)

        reports: list[RunReport] = []
        touched_docs: list[str] = []
        touched_entities: set[str] = set()

        for name in selected:
            report = RunReport(crawler=name)
            errors: list[str] = []
            params = configs.get(name, {})
            self.log.info("crawling %s", name)
            try:
                crawler = build_crawler(name, params, self.ctx)
                count = 0
                for raw in crawler.crawl():
                    if limit and count >= int(limit):
                        break
                    count += 1
                    try:
                        doc, status, chunk_count = self._process(raw, crawler, force=force)
                    except Exception as exc:
                        report.docs_failed += 1
                        message = f"{raw.external_id}: {type(exc).__name__}: {exc}"
                        errors.append(message)
                        self.log.warning("failed %s", message)
                        continue
                    if doc is None:
                        report.docs_skipped += 1
                        continue
                    if status == "new":
                        report.docs_new += 1
                    elif status == "updated":
                        report.docs_updated += 1
                    else:
                        report.docs_skipped += 1
                    if status != "skipped":
                        report.chunks += chunk_count
                        report.entities += len(doc.entities)
                        report.metrics += len(doc.metrics)
                        touched_docs.append(doc.doc_id)
                        touched_entities.update(e.entity_id for e in doc.entities)
                crawler.finalize()
                status = "ok" if not errors else "partial"
                report.finish(status, "; ".join(errors[:3]))
            except Exception as exc:
                self.log.error("crawler %s failed: %s", name, exc)
                report.finish("error", f"{type(exc).__name__}: {exc}")
            self.store.log_run(report)
            reports.append(report)
            if not self.log.isEnabledFor(logging.DEBUG):
                print("  " + report.summary())

        if rebuild:
            self.rebuild_graph()
        self.store.refresh_entity_counts()
        self.store.prune_orphan_entities()
        if write_vault and (touched_docs or touched_entities):
            written = self.vault.write_touched(touched_docs, sorted(touched_entities))
            self.log.info("vault: %s document(s), %s entity note(s)", written["documents"], written["entities"])
        return reports

    def _select(self, names: Sequence[str] | None, configs: dict[str, dict[str, Any]],
                available: dict[str, Any]) -> list[str]:
        if names and list(names) != ["all"]:
            missing = [n for n in names if n not in available]
            if missing:
                raise KeyError(
                    f"Unknown crawler(s): {', '.join(missing)}. "
                    f"Available: {', '.join(sorted(available))}"
                )
            return list(names)
        selected = [
            name for name, params in configs.items()
            if name in available and params.get("enabled", True)
        ]
        if not selected:
            self.log.warning("no crawlers enabled in config/crawlers.toml")
        return selected

    # -- one document -----------------------------------------------------
    def _process(self, raw: RawDoc, crawler: Any, force: bool = False) -> tuple[Document | None, str, int]:
        raw.text = normalize_text(truncate(raw.text, self.config.max_chars_per_doc))
        if not raw.text.strip():
            raise ValueError("no extractable text")
        if not raw.title.strip():
            raw.title = raw.external_id
        raw = crawler.enrich(raw)

        doc = Document.from_raw(raw)
        doc.word_count = word_count(doc.text)
        doc_hash = content_hash(doc.text)

        existing_hash = self.store.document_hash(doc.doc_id)
        if existing_hash == doc_hash and not force:
            return doc, "skipped", 0

        self._processed += 1
        if self._processed % 20 == 0:
            self._known_entities = self.store.known_entity_map()

        extracted = extract_entities(
            doc.text,
            max_entities=self.max_entities,
            known_entities=self._known_entities,
            watchlist_tickers=self.watchlist,
            extra_companies=self._extra_companies(doc),
        )
        doc.entities = merge_entities([raw.entities, extracted], self.max_entities)
        doc.metrics = merge_metrics(
            [raw.metrics, extract_metrics(doc.text, default_period=(doc.published_at or "")[:4])]
        )

        chunks = chunk_document(
            doc.doc_id, doc.text,
            chunk_chars=self.config.chunk_chars,
            overlap=self.config.chunk_overlap,
        )
        if chunks:
            vectors = self.embedder.embed_documents([c.text for c in chunks])
            for chunk, vector in zip(chunks, vectors):
                chunk.embedding = vector

        status = self.store.upsert_document(doc, chunks, doc_hash)
        if status != "skipped":
            # New entities become recognizable for the rest of this run.
            for entity in doc.entities:
                self._known_entities.setdefault(entity.key, (entity.name, entity.type))
        return doc, status, len(chunks)

    def _extra_companies(self, doc: Document) -> list[str]:
        meta = doc.metadata or {}
        names = []
        for key in ("company", "companies", "registrant"):
            value = meta.get(key)
            if isinstance(value, str):
                names.append(value)
            elif isinstance(value, (list, tuple)):
                names.extend(str(v) for v in value)
        return [n for n in names if n]

    # -- maintenance ------------------------------------------------------
    def rebuild_graph(self) -> int:
        return build_relations(self.store, co_mention_window=self.co_mention_window)

    def rebuild(self, include_vault: bool = True) -> dict[str, Any]:
        edges = self.rebuild_graph()
        self.store.refresh_entity_counts()
        self.store.prune_orphan_entities()
        result: dict[str, Any] = {"edges": edges}
        if include_vault:
            result.update(self.vault.write_all())
        return result

    def reindex(self) -> dict[str, int]:
        """Re-chunk and re-embed every document (after changing chunking/embeddings)."""
        docs = self.store.query("SELECT doc_id, text FROM documents")
        total_chunks = 0
        for doc in docs:
            chunks = chunk_document(
                doc["doc_id"], doc["text"],
                chunk_chars=self.config.chunk_chars,
                overlap=self.config.chunk_overlap,
            )
            if chunks:
                vectors = self.embedder.embed_documents([c.text for c in chunks])
                for chunk, vector in zip(chunks, vectors):
                    chunk.embedding = vector
            total_chunks += self.store.replace_chunks(doc["doc_id"], chunks)
        return {"documents": len(docs), "chunks": total_chunks}

    # -- ad-hoc ingestion -------------------------------------------------
    def ingest_paths(self, paths: Sequence[str], kind: str = "note", tags: Sequence[str] | None = None) -> RunReport:
        """Ingest arbitrary paths without editing crawlers.toml."""
        params = {
            "paths": list(paths),
            "default_kind": kind,
            "tags": list(tags or ["private", "adhoc"]),
        }
        crawler = LocalFolderCrawler(params, self.ctx)
        report = RunReport(crawler="adhoc")
        touched_docs: list[str] = []
        touched_entities: set[str] = set()
        try:
            for raw in crawler.crawl():
                try:
                    doc, status, _chunks = self._process(raw, crawler)
                except Exception as exc:
                    report.docs_failed += 1
                    self.log.warning("failed %s: %s", raw.external_id, exc)
                    continue
                if doc is None:
                    continue
                if status == "new":
                    report.docs_new += 1
                elif status == "updated":
                    report.docs_updated += 1
                else:
                    report.docs_skipped += 1
                if status != "skipped":
                    touched_docs.append(doc.doc_id)
                    touched_entities.update(e.entity_id for e in doc.entities)
                    report.metrics += len(doc.metrics)
            report.finish("ok" if not report.docs_failed else "partial")
        except Exception as exc:
            report.finish("error", str(exc))
        self.store.log_run(report)
        self.rebuild_graph()
        self.store.refresh_entity_counts()
        self.store.prune_orphan_entities()
        if touched_docs:
            self.vault.write_touched(touched_docs, sorted(touched_entities))
        return report
