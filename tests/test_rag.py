"""Retrieval and chat behavior."""

from __future__ import annotations

from docbrain.rag.chat import BrainChat
from docbrain.rag.llm import ExtractiveLLM


def test_ask_returns_citations_and_connections(brain):
    chat = BrainChat(brain.config, store=brain.store)
    answer = chat.ask("What does the corpus say about AI data center capex and energy demand?", k=6)

    assert answer.citations
    assert answer.text
    assert "[1]" in answer.text  # extractive answers always cite
    assert answer.backend == "extractive"
    assert isinstance(answer.connections, list)


def test_extractive_llm_is_grounded():
    llm = ExtractiveLLM()
    sources = [
        {
            "index": 1,
            "title": "Energy thesis",
            "source": "local_folder",
            "published_at": "2025-02-10",
            "kind": "note",
            "text": (
                "Power demand from artificial intelligence data centers is the first structural "
                "increase in US electricity demand in two decades. Utilities with long-term "
                "hyperscaler contracts re-rate first."
            ),
        }
    ]
    answer = llm.generate("Why is power demand rising?", sources)
    assert "data centers" in answer.lower()
    assert "[1]" in answer

    empty = llm.generate("anything", [])
    assert "nothing" in empty.lower()


def test_explain_connection(brain):
    chat = BrainChat(brain.config, store=brain.store)
    result = chat.explain_connection("Apple", "NVIDIA")
    assert "error" not in result
    assert result["left"]["name"]
    assert result["right"]["name"]
    assert isinstance(result["shared_documents"], list)


def test_entity_report_has_metrics(brain):
    chat = BrainChat(brain.config, store=brain.store)
    report = chat.entity_report("Exxon Mobil Corporation")
    assert "error" not in report
    assert report["documents"]
    names = {metric["name"] for metric in report["metrics"]}
    assert "revenue" in names or "capex" in names
