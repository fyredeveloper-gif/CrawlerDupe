"""Chunking + hybrid retrieval (BM25 via FTS5, plus vector search).

Fusion uses reciprocal rank fusion (RRF): robust, needs no score calibration
between two very different scoring functions, and works with any embedder.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from ..models import Chunk, Hit
from ..store import Store
from ..utils import split_sentences
from .embeddings import Embedder

RRF_K = 60


def chunk_text(text: str, chunk_chars: int = 1200, overlap: int = 200) -> list[str]:
    """Paragraph-aware chunking with character overlap between neighbours."""
    text = (text or "").strip()
    if not text:
        return []
    chunk_chars = max(200, chunk_chars)
    overlap = max(0, min(overlap, chunk_chars // 2))

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_chars:
            pieces.append(paragraph)
            continue
        # Oversized paragraph: pack sentences, splitting any monster sentence.
        buffer = ""
        for sentence in split_sentences(paragraph) or [paragraph]:
            while len(sentence) > chunk_chars:
                if buffer:
                    pieces.append(buffer)
                    buffer = ""
                pieces.append(sentence[:chunk_chars])
                sentence = sentence[chunk_chars - overlap:] if overlap else sentence[chunk_chars:]
            if len(buffer) + len(sentence) + 1 > chunk_chars and buffer:
                pieces.append(buffer)
                buffer = sentence
            else:
                buffer = f"{buffer} {sentence}".strip()
        if buffer:
            pieces.append(buffer)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > chunk_chars:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # Start the next chunk with a clean tail (prefer a sentence boundary).
            if tail:
                boundary = max(tail.rfind(". "), tail.rfind("\n"))
                tail = tail[boundary + 2:] if boundary > 0 else tail
            current = f"{tail}\n\n{piece}".strip()
        else:
            current = f"{current}\n\n{piece}".strip() if current else piece
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


def chunk_document(doc_id: str, text: str, chunk_chars: int = 1200, overlap: int = 200) -> list[Chunk]:
    return [
        Chunk(chunk_id=f"{doc_id}:{i:04d}", doc_id=doc_id, ordinal=i, text=text_piece)
        for i, text_piece in enumerate(chunk_text(text, chunk_chars, overlap))
    ]


class HybridSearch:
    def __init__(self, store: Store, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    # -- individual modes -------------------------------------------------
    def keyword(self, query: str, k: int = 8) -> list[Hit]:
        return [_to_hit(row, row.get("score", 0.0)) for row in self.store.search_fts(query, k)]

    def vector(self, query: str, k: int = 8) -> list[Hit]:
        query_vec = self.embedder.embed_query(query)
        scored: list[tuple[float, str]] = []
        for row in self.store.chunk_index():
            blob = row.get("embedding")
            if not blob:
                continue
            from array import array

            arr = array("f")
            arr.frombytes(blob)
            if len(arr) != len(query_vec):
                continue
            score = sum(a * b for a, b in zip(arr, query_vec))
            if score > 0:
                scored.append((score, row["chunk_id"]))
        scored.sort(reverse=True)
        top = scored[: max(k, 1)]
        details = self.store.chunks_by_ids([cid for _, cid in top])
        return [
            _to_hit(details[cid], score) for score, cid in top if cid in details
        ]

    # -- fused ------------------------------------------------------------
    def search(
        self,
        query: str,
        k: int = 8,
        mode: str = "hybrid",
        per_mode: int | None = None,
    ) -> list[Hit]:
        query = (query or "").strip()
        if not query:
            return []
        per_mode = per_mode or max(k * 4, 20)
        if mode == "keyword":
            return self.keyword(query, k)
        if mode == "vector":
            return self.vector(query, k)

        keyword_hits = self.keyword(query, per_mode)
        vector_hits = self.vector(query, per_mode)

        fused: dict[str, dict[str, Any]] = {}
        for rank, hit in enumerate(keyword_hits):
            entry = fused.setdefault(hit.chunk_id, {"hit": hit, "score": 0.0})
            entry["score"] += 1.0 / (RRF_K + rank + 1)
            entry["hit"].score = max(entry["hit"].score, hit.score)
        for rank, hit in enumerate(vector_hits):
            entry = fused.setdefault(hit.chunk_id, {"hit": hit, "score": 0.0})
            entry["score"] += 1.0 / (RRF_K + rank + 1)
        ranked = sorted(fused.values(), key=lambda e: -e["score"])[:k]
        out = []
        for entry in ranked:
            hit = entry["hit"]
            hit.score = round(entry["score"], 6)
            out.append(hit)
        return out


def _to_hit(row: dict[str, Any], score: float) -> Hit:
    return Hit(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        title=row.get("title") or "Untitled",
        text=row.get("text") or "",
        score=float(score),
        source=row.get("source") or "",
        url=row.get("url"),
        published_at=row.get("published_at"),
        kind=row.get("kind") or "",
        ordinal=int(row.get("ordinal") or 0),
    )


def dedupe_hits(hits: Sequence[Hit], max_per_doc: int = 2) -> list[Hit]:
    """Keep the best chunks per document so answers are not one document repeated."""
    counts: dict[str, int] = {}
    out: list[Hit] = []
    for hit in hits:
        n = counts.get(hit.doc_id, 0)
        if n >= max_per_doc:
            continue
        counts[hit.doc_id] = n + 1
        out.append(hit)
    return out
