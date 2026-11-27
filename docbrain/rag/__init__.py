"""Retrieval-augmented generation over the local brain."""

from .chat import BrainChat
from .embeddings import HashingEmbedder, OllamaEmbedder, get_embedder
from .index import HybridSearch, chunk_document, chunk_text
from .llm import ExtractiveLLM, OllamaLLM, OpenAICompatLLM, get_llm

__all__ = [
    "BrainChat",
    "HashingEmbedder",
    "OllamaEmbedder",
    "get_embedder",
    "HybridSearch",
    "chunk_document",
    "chunk_text",
    "ExtractiveLLM",
    "OllamaLLM",
    "OpenAICompatLLM",
    "get_llm",
]
