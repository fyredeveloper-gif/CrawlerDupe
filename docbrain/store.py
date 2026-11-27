"""The local brain: one SQLite file holding everything.

Design notes
------------
* `documents` keeps the full cleaned text; `chunks` keeps overlapping windows
  with embeddings for retrieval; `chunks_fts` is an FTS5 index over chunk text.
* `entities` + `doc_entities` model mentions, `metrics` holds normalized numeric
  facts, and `relations` holds entity-to-entity edges used by the graph view.
* Nothing leaves the machine. No server, no background daemon.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from array import array
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .models import Chunk, Document, Entity, Metric, RunReport
from .utils import content_hash, utc_now

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,
    source        TEXT NOT NULL,
    external_id   TEXT NOT NULL,
    title         TEXT NOT NULL,
    url           TEXT,
    path          TEXT,
    published_at  TEXT,
    kind          TEXT NOT NULL DEFAULT 'document',
    text          TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    word_count    INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    tags          TEXT NOT NULL DEFAULT '',
    ingested_at   TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    UNIQUE (source, external_id)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  TEXT PRIMARY KEY,
    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ordinal   INTEGER NOT NULL,
    text      TEXT NOT NULL,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS entities (
    entity_id       TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    key             TEXT NOT NULL,
    type            TEXT NOT NULL,
    salience        REAL NOT NULL DEFAULT 1.0,
    doc_count       INTEGER NOT NULL DEFAULT 0,
    identifiers_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (type, key)
);
CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(type);
CREATE INDEX IF NOT EXISTS idx_entities_doc_count ON entities(doc_count DESC);

CREATE TABLE IF NOT EXISTS doc_entities (
    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    count     INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (doc_id, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_doc_entities_entity ON doc_entities(entity_id);

CREATE TABLE IF NOT EXISTS metrics (
    metric_id TEXT PRIMARY KEY,
    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    entity_id TEXT,
    name      TEXT NOT NULL,
    value     REAL,
    unit      TEXT NOT NULL DEFAULT '',
    period    TEXT NOT NULL DEFAULT '',
    raw       TEXT NOT NULL DEFAULT '',
    context   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_metrics_doc ON metrics(doc_id);
CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(name, period);

CREATE TABLE IF NOT EXISTS relations (
    src_id       TEXT NOT NULL,
    dst_id       TEXT NOT NULL,
    kind         TEXT NOT NULL,
    weight       REAL NOT NULL DEFAULT 1.0,
    evidence_doc TEXT,
    PRIMARY KEY (src_id, dst_id, kind)
);
CREATE INDEX IF NOT EXISTS idx_relations_src ON relations(src_id);
CREATE INDEX IF NOT EXISTS idx_relations_dst ON relations(dst_id);

CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    crawler     TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    finished_at TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'running',
    docs_new    INTEGER NOT NULL DEFAULT 0,
    docs_updated INTEGER NOT NULL DEFAULT 0,
    docs_skipped INTEGER NOT NULL DEFAULT 0,
    docs_failed INTEGER NOT NULL DEFAULT 0,
    chunks      INTEGER NOT NULL DEFAULT 0,
    entities    INTEGER NOT NULL DEFAULT 0,
    metrics     INTEGER NOT NULL DEFAULT 0,
    message     TEXT NOT NULL DEFAULT ''
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    title,
    body,
    tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _pack(values: Sequence[float]) -> bytes:
    return array("f", values).tobytes()


def _unpack(blob: bytes | None) -> list[float]:
    if not blob:
        return []
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


class Store:
    """Thin, explicit data layer. Everything is a plain method call."""

    def __init__(self, db_path: str | Path, create: bool = True):
        self.db_path = Path(db_path)
        if create:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        if create:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # -- plumbing ---------------------------------------------------------
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        return _row_to_dict(self._conn.execute(sql, params).fetchone())

    # -- documents --------------------------------------------------------
    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        doc = self.query_one("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        if doc:
            doc["metadata"] = json.loads(doc.get("metadata_json") or "{}")
            doc["tags_list"] = [t for t in (doc.get("tags") or "").split(",") if t]
        return doc

    def find_document(self, source: str, external_id: str) -> dict[str, Any] | None:
        return self.query_one(
            "SELECT * FROM documents WHERE source = ? AND external_id = ?", (source, external_id)
        )

    def document_hash(self, doc_id: str) -> str | None:
        row = self.query_one("SELECT content_hash FROM documents WHERE doc_id = ?", (doc_id,))
        return row["content_hash"] if row else None

    def upsert_document(self, doc: Document, chunks: Sequence[Chunk], doc_hash: str | None = None) -> str:
        """Insert or replace a document and all derived rows. Returns 'new' | 'updated'."""
        doc_hash = doc_hash or content_hash(doc.text)
        now = utc_now()
        existing = self.find_document(doc.source, doc.external_id)
        with self.tx() as conn:
            if existing:
                # doc_id is derived from (source, external_id), so it is unchanged.
                conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc.doc_id,))
                conn.execute("DELETE FROM doc_entities WHERE doc_id = ?", (doc.doc_id,))
                conn.execute("DELETE FROM metrics WHERE doc_id = ?", (doc.doc_id,))
                conn.execute(
                    """UPDATE documents SET title=?, url=?, path=?, published_at=?, kind=?,
                       text=?, content_hash=?, word_count=?, metadata_json=?, tags=?, updated_at=?
                       WHERE doc_id=?""",
                    (
                        doc.title, doc.url, doc.path, doc.published_at, doc.kind,
                        doc.text, doc_hash, doc.word_count,
                        json.dumps(doc.metadata, ensure_ascii=False, default=str),
                        ",".join(doc.tags), now, doc.doc_id,
                    ),
                )
                status = "updated"
            else:
                conn.execute(
                    "INSERT INTO documents (doc_id, source, external_id, title, url, path, published_at, "
                    "kind, text, content_hash, word_count, metadata_json, tags, ingested_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        doc.doc_id, doc.source, doc.external_id, doc.title, doc.url, doc.path,
                        doc.published_at, doc.kind, doc.text, doc_hash, doc.word_count,
                        json.dumps(doc.metadata, ensure_ascii=False, default=str),
                        ",".join(doc.tags), now, now,
                    ),
                )
                status = "new"

            for chunk in chunks:
                conn.execute(
                    "INSERT OR REPLACE INTO chunks (chunk_id, doc_id, ordinal, text, embedding) VALUES (?,?,?,?,?)",
                    (
                        chunk.chunk_id, doc.doc_id, chunk.ordinal, chunk.text,
                        _pack(chunk.embedding) if chunk.embedding else None,
                    ),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, doc_id, title, body) VALUES (?,?,?,?)",
                    (chunk.chunk_id, doc.doc_id, doc.title, chunk.text),
                )

            for entity in doc.entities:
                entity_id = self._upsert_entity_tx(conn, entity)
                conn.execute(
                    "INSERT INTO doc_entities (doc_id, entity_id, count) VALUES (?,?,?) "
                    "ON CONFLICT(doc_id, entity_id) DO UPDATE SET count = count + excluded.count",
                    (doc.doc_id, entity_id, entity.count),
                )
            for metric in doc.metrics:
                self._insert_metric_tx(conn, doc.doc_id, metric)
        return status

    def replace_chunks(self, doc_id: str, chunks: Sequence[Chunk]) -> int:
        """Swap in new chunks/embeddings without touching entities or metrics."""
        with self.tx() as conn:
            title_row = conn.execute("SELECT title FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            if not title_row:
                return 0
            title = title_row["title"]
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            for chunk in chunks:
                conn.execute(
                    "INSERT OR REPLACE INTO chunks (chunk_id, doc_id, ordinal, text, embedding) VALUES (?,?,?,?,?)",
                    (chunk.chunk_id, doc_id, chunk.ordinal, chunk.text,
                     _pack(chunk.embedding) if chunk.embedding else None),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, doc_id, title, body) VALUES (?,?,?,?)",
                    (chunk.chunk_id, doc_id, title, chunk.text),
                )
        return len(chunks)

    def documents(
        self,
        limit: int = 100,
        source: str | None = None,
        kind: str | None = None,
        search: str | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses, params = ["1=1"], []
        if source:
            clauses.append("source = ?")
            params.append(source)
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if search:
            clauses.append("title LIKE ?")
            params.append(f"%{search}%")
        params.extend([limit, offset])
        return self.query(
            f"SELECT doc_id, source, external_id, title, url, path, published_at, kind, word_count, "
            f"tags, updated_at FROM documents WHERE {' AND '.join(clauses)} "
            f"ORDER BY COALESCE(published_at, updated_at) DESC LIMIT ? OFFSET ?",
            params,
        )

    def recent_documents(self, limit: int = 8) -> list[dict[str, Any]]:
        return self.query(
            "SELECT doc_id, title, source, kind, published_at, url FROM documents "
            "ORDER BY ingested_at DESC LIMIT ?", (limit,)
        )

    # -- entities ---------------------------------------------------------
    def _upsert_entity_tx(self, conn: sqlite3.Connection, entity: Entity) -> str:
        entity_id = entity.entity_id
        row = conn.execute("SELECT entity_id, salience, identifiers_json FROM entities WHERE entity_id = ?",
                           (entity_id,)).fetchone()
        if row:
            merged = json.loads(row["identifiers_json"] or "{}")
            merged.update({k: v for k, v in entity.identifiers.items() if v})
            conn.execute(
                "UPDATE entities SET salience = MAX(salience, ?), identifiers_json = ? WHERE entity_id = ?",
                (entity.salience, json.dumps(merged), entity_id),
            )
            if entity.type == "company":
                conn.execute(
                    "UPDATE entities SET name = ? WHERE entity_id = ? AND length(?) > length(name)",
                    (entity.name, entity_id, entity.name),
                )
        else:
            conn.execute(
                "INSERT INTO entities (entity_id, name, key, type, salience, identifiers_json) "
                "VALUES (?,?,?,?,?,?)",
                (entity_id, entity.name, entity.key, entity.type, entity.salience,
                 json.dumps(entity.identifiers)),
            )
        return entity_id

    def refresh_entity_counts(self) -> None:
        with self.tx() as conn:
            conn.execute(
                "UPDATE entities SET doc_count = "
                "(SELECT COUNT(*) FROM doc_entities WHERE doc_entities.entity_id = entities.entity_id)"
            )

    def prune_orphan_entities(self) -> int:
        """Drop entities no longer mentioned by any document (after a re-extract)."""
        with self.tx() as conn:
            cursor = conn.execute(
                """DELETE FROM entities WHERE entity_id NOT IN (SELECT entity_id FROM doc_entities)
                   AND entity_id NOT IN (SELECT src_id FROM relations)
                   AND entity_id NOT IN (SELECT dst_id FROM relations)"""
            )
            return int(cursor.rowcount or 0)

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        entity = self.query_one("SELECT * FROM entities WHERE entity_id = ?", (entity_id,))
        if entity:
            entity["identifiers"] = json.loads(entity.get("identifiers_json") or "{}")
        return entity

    def resolve_entity(self, name: str, entity_type: str | None = None) -> dict[str, Any] | None:
        """Look up by exact key, display name, or ticker identifier."""
        from .utils import name_key

        key = name_key(name)
        params: list[Any] = [key, name, name]
        sql = "SELECT * FROM entities WHERE (key = ? OR lower(name) = lower(?) OR entity_id = ?)"
        if entity_type:
            sql += " AND type = ?"
            params.append(entity_type)
        sql += " ORDER BY doc_count DESC LIMIT 1"
        entity = self.query_one(sql, params)
        if entity:
            entity["identifiers"] = json.loads(entity.get("identifiers_json") or "{}")
        return entity

    def entities(
        self,
        limit: int = 100,
        entity_type: str | None = None,
        search: str | None = None,
        min_docs: int = 1,
    ) -> list[dict[str, Any]]:
        clauses, params = ["doc_count >= ?"], [min_docs]
        if entity_type:
            clauses.append("type = ?")
            params.append(entity_type)
        if search:
            clauses.append("(name LIKE ? OR key LIKE ?)")
            params.extend([f"%{search}%", f"%{search.lower()}%"])
        params.append(limit)
        return self.query(
            f"SELECT * FROM entities WHERE {' AND '.join(clauses)} "
            f"ORDER BY doc_count DESC, salience DESC LIMIT ?",
            params,
        )

    def entity_counts_by_type(self) -> dict[str, int]:
        rows = self.query("SELECT type, COUNT(*) AS n FROM entities GROUP BY type")
        return {r["type"]: r["n"] for r in rows}

    def known_entity_map(self, limit: int = 400) -> dict[str, tuple[str, str]]:
        rows = self.query(
            "SELECT name, key, type FROM entities WHERE doc_count > 0 AND length(key) >= 4 "
            "ORDER BY doc_count DESC, salience DESC LIMIT ?",
            (limit,),
        )
        return {r["key"]: (r["name"], r["type"]) for r in rows}

    # -- mentions / metrics ----------------------------------------------
    def document_entities(self, doc_id: str) -> list[dict[str, Any]]:
        return self.query(
            "SELECT e.*, de.count FROM doc_entities de JOIN entities e ON e.entity_id = de.entity_id "
            "WHERE de.doc_id = ? ORDER BY e.salience DESC", (doc_id,)
        )

    def entity_documents(self, entity_id: str, limit: int = 50) -> list[dict[str, Any]]:
        return self.query(
            "SELECT d.doc_id, d.title, d.source, d.kind, d.published_at, d.url, d.path, de.count "
            "FROM doc_entities de JOIN documents d ON d.doc_id = de.doc_id "
            "WHERE de.entity_id = ? ORDER BY COALESCE(d.published_at, d.updated_at) DESC LIMIT ?",
            (entity_id, limit),
        )

    def _insert_metric_tx(self, conn: sqlite3.Connection, doc_id: str, metric: Metric) -> None:
        metric_id = hashlib.sha1(
            f"{doc_id}|{metric.name}|{metric.period}|{metric.value}|{metric.unit}".encode()
        ).hexdigest()[:16]
        conn.execute(
            "INSERT OR REPLACE INTO metrics (metric_id, doc_id, entity_id, name, value, unit, period, raw, context) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (metric_id, doc_id, None, metric.name, metric.value, metric.unit, metric.period,
             metric.raw, metric.context),
        )

    def document_metrics(self, doc_id: str) -> list[dict[str, Any]]:
        return self.query(
            "SELECT * FROM metrics WHERE doc_id = ? ORDER BY name, period", (doc_id,)
        )

    def metric_series(self, name: str, limit: int = 100) -> list[dict[str, Any]]:
        return self.query(
            "SELECT m.*, d.title, d.published_at, d.source FROM metrics m "
            "JOIN documents d ON d.doc_id = m.doc_id WHERE m.name = ? "
            "ORDER BY COALESCE(NULLIF(m.period, ''), d.published_at, d.updated_at) ASC LIMIT ?",
            (name, limit),
        )

    def metric_names(self) -> list[dict[str, Any]]:
        return self.query(
            "SELECT name, COUNT(*) AS n, COUNT(DISTINCT doc_id) AS docs, MAX(period) AS latest "
            "FROM metrics GROUP BY name ORDER BY docs DESC, n DESC"
        )

    def count_metrics(self) -> int:
        return self.query_one("SELECT COUNT(*) AS n FROM metrics")["n"]

    # -- search -----------------------------------------------------------
    @staticmethod
    def fts_query(text: str) -> str:
        import re

        phrases = re.findall(r'"([^"]+)"', text or "")
        terms = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-\+\.]*", text or "")
        parts = [f'"{p}"' for p in phrases]
        parts += [f'"{t}"' for t in terms if t.lower() not in {"and", "or", "not", "near"}]
        return " OR ".join(dict.fromkeys(parts))

    def search_fts(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        match = self.fts_query(query)
        if not match:
            return []
        try:
            rows = self.query(
                "SELECT c.chunk_id, c.doc_id, c.ordinal, c.text, d.title, d.source, d.url, "
                "d.published_at, d.kind, bm25(chunks_fts) AS rank "
                "FROM chunks_fts JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id "
                "JOIN documents d ON d.doc_id = c.doc_id "
                "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                (match, limit),
            )
        except sqlite3.OperationalError:
            return []
        for row in rows:
            row["score"] = -float(row.pop("rank") or 0.0)
        return rows

    def chunk_index(self) -> list[dict[str, Any]]:
        return self.query("SELECT chunk_id, doc_id, ordinal, text, embedding FROM chunks")

    def chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self.query(
            f"SELECT c.chunk_id, c.doc_id, c.ordinal, c.text, d.title, d.source, d.url, "
            f"d.published_at, d.kind FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
            f"WHERE c.chunk_id IN ({placeholders})",
            list(chunk_ids),
        )
        return {r["chunk_id"]: r for r in rows}

    # -- relations --------------------------------------------------------
    def replace_relations(self, relations: Iterable[tuple[str, str, str, float, str | None]]) -> int:
        rows = list(relations)
        with self.tx() as conn:
            conn.execute("DELETE FROM relations")
            conn.executemany(
                "INSERT INTO relations (src_id, dst_id, kind, weight, evidence_doc) VALUES (?,?,?,?,?) "
                "ON CONFLICT(src_id, dst_id, kind) DO UPDATE SET weight = weight + excluded.weight",
                rows,
            )
        return len(rows)

    def neighbors(self, entity_id: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.query(
            """SELECT r.src_id AS entity_id, r.kind, r.weight, e.name, e.type
               FROM relations r JOIN entities e ON e.entity_id = r.src_id
               WHERE r.dst_id = ? ORDER BY r.weight DESC LIMIT ?""",
            (entity_id, limit),
        )
        rows += self.query(
            """SELECT r.dst_id AS entity_id, r.kind, r.weight, e.name, e.type
               FROM relations r JOIN entities e ON e.entity_id = r.dst_id
               WHERE r.src_id = ? ORDER BY r.weight DESC LIMIT ?""",
            (entity_id, limit),
        )
        rows.sort(key=lambda r: -r["weight"])
        return rows[:limit]

    def subgraph(self, entity_limit: int = 40, min_weight: float = 1.0) -> dict[str, list[dict[str, Any]]]:
        entities = self.entities(limit=entity_limit, min_docs=1)
        ids = [e["entity_id"] for e in entities]
        if not ids:
            return {"nodes": [], "edges": []}
        placeholders = ",".join("?" for _ in ids)
        edges = self.query(
            f"SELECT * FROM relations WHERE weight >= ? AND src_id IN ({placeholders}) "
            f"AND dst_id IN ({placeholders}) ORDER BY weight DESC LIMIT 500",
            [min_weight, *ids, *ids],
        )
        return {
            "nodes": [
                {"id": e["entity_id"], "name": e["name"], "type": e["type"], "docs": e["doc_count"]}
                for e in entities
            ],
            "edges": [
                {"source": e["src_id"], "target": e["dst_id"], "kind": e["kind"], "weight": e["weight"]}
                for e in edges
            ],
        }

    def count_relations(self) -> int:
        return self.query_one("SELECT COUNT(*) AS n FROM relations")["n"]

    # -- runs / stats -----------------------------------------------------
    def log_run(self, report: RunReport) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO runs (crawler, started_at, finished_at, status, docs_new, docs_updated, "
                "docs_skipped, docs_failed, chunks, entities, metrics, message) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    report.crawler, report.started_at, report.finished_at, report.status,
                    report.docs_new, report.docs_updated, report.docs_skipped, report.docs_failed,
                    report.chunks, report.entities, report.metrics, report.message,
                ),
            )

    def recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM runs ORDER BY run_id DESC LIMIT ?", (limit,))

    def stats(self) -> dict[str, Any]:
        docs = self.query_one(
            "SELECT COUNT(*) AS n, COALESCE(SUM(word_count),0) AS words, "
            "COUNT(DISTINCT source) AS sources, MAX(updated_at) AS last_update FROM documents"
        ) or {}
        return {
            "documents": docs.get("n", 0),
            "words": docs.get("words", 0),
            "sources": docs.get("sources", 0),
            "entities": self.query_one("SELECT COUNT(*) AS n FROM entities")["n"],
            "relations": self.count_relations(),
            "metrics": self.count_metrics(),
            "chunks": self.query_one("SELECT COUNT(*) AS n FROM chunks")["n"],
            "last_update": docs.get("last_update") or "",
            "by_type": self.entity_counts_by_type(),
        }

    def source_counts(self) -> list[dict[str, Any]]:
        return self.query(
            "SELECT source, COUNT(*) AS docs, SUM(word_count) AS words, MAX(updated_at) AS updated "
            "FROM documents GROUP BY source ORDER BY docs DESC"
        )

    def doc_type_counts(self) -> list[dict[str, Any]]:
        return self.query(
            "SELECT kind, COUNT(*) AS docs FROM documents GROUP BY kind ORDER BY docs DESC"
        )

    def ingestion_timeline(self, days: int = 60) -> list[dict[str, Any]]:
        return self.query(
            "SELECT substr(COALESCE(published_at, ingested_at), 1, 10) AS day, COUNT(*) AS docs "
            "FROM documents GROUP BY day ORDER BY day DESC LIMIT ?",
            (days,),
        )


