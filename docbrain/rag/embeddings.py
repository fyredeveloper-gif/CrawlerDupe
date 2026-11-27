"""Embedding backends.

The default `hashing` backend is a signed feature-hashing vectorizer: no model
download, fully deterministic, fast enough for tens of thousands of chunks, and
surprisingly usable for "find related notes" when combined with BM25. For better
semantic recall, install sentence-transformers or point at a local Ollama model.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\+\#\.\-]*")
STOPWORDS = frozenset(
    """a an the and or but if then than that this these those of to in on for with as by at from
    is are was were be been being it its into about over under not no nor do does did done have has
    had having will would can could should may might must we our you your they their he she his her
    i me my mine us them which who whom what when where why how all any both each few more most
    other some such only own same so too very s t just don now also""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in STOPWORDS]


def _stable_hash(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


class Embedder:
    name: str = "base"
    dim: int = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashingEmbedder(Embedder):
    """Signed hashing of unigrams + bigrams, sublinear TF, L2 normalized."""

    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = max(64, int(dim))

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        counts = Counter(tokens)
        for token, count in counts.items():
            h = _stable_hash(token)
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[idx] += sign * (1.0 + math.log(count))
        for left, right in zip(tokens, tokens[1:]):
            h = _stable_hash(f"{left}_{right}")
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[idx] += 0.5 * sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional
            raise RuntimeError(
                "embed_backend = 'sentence-transformers' requires: pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(model)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vectors]


class OllamaEmbedder(Embedder):
    name = "ollama"

    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dim = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        import httpx

        try:
            response = httpx.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": list(texts)},
                timeout=120,
            )
            response.raise_for_status()
            embeddings = response.json().get("embeddings") or []
        except Exception as exc:  # pragma: no cover - needs a local server
            raise RuntimeError(
                f"Ollama embeddings unavailable at {self.base_url} (model {self.model}): {exc}. "
                f"Start it with `ollama serve` and `ollama pull {self.model}`."
            ) from exc
        if embeddings and not self.dim:
            self.dim = len(embeddings[0])
        return [list(map(float, v)) for v in embeddings]


@lru_cache(maxsize=4)
def _cached_embedder(backend: str, model: str, dim: int, base_url: str) -> Embedder:
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model)
    if backend == "ollama":
        return OllamaEmbedder(model, base_url)
    return HashingEmbedder(dim)


def get_embedder(backend: str = "hashing", model: str = "", dim: int = 512,
                 base_url: str = "http://localhost:11434") -> Embedder:
    return _cached_embedder(backend or "hashing", model or "", int(dim), base_url)
