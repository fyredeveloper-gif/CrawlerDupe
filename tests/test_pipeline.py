"""End-to-end pipeline + Obsidian vault tests."""

from __future__ import annotations

from pathlib import Path

from docbrain.vault import AUTO_END, AUTO_START


def test_ingest_creates_documents(brain):
    stats = brain.store.stats()
    assert stats["documents"] >= 4
    assert stats["entities"] > 5
    assert stats["metrics"] > 3
    sources = {row["source"] for row in brain.store.source_counts()}
    assert {"local_folder", "sec_edgar"} <= sources


def test_public_private_bridge(brain):
    from docbrain.rag.chat import BrainChat

    chat = BrainChat(brain.config, store=brain.store)
    bridges = {row["name"]: row for row in chat.bridges()}
    assert any("Apple" in name for name in bridges)
    assert any("Exxon" in name for name in bridges)
    apple = next(row for name, row in bridges.items() if "Apple" in name)
    assert "sec_edgar" in apple["sources"]
    assert "local_folder" in apple["sources"]


def test_vault_pages_are_bidirectional(brain):
    vault = brain.config.vault_dir
    doc_pages = list((vault / "01 Sources").rglob("*.md"))
    entity_pages = list((vault / "02 Entities").rglob("*.md"))
    assert doc_pages, "no source notes written"
    assert entity_pages, "no entity notes written"

    apple_page = next(p for p in entity_pages if p.stem.startswith("Apple"))
    apple_text = apple_page.read_text()
    assert "[[20" in apple_text, "entity page should link to its documents"
    assert AUTO_START in apple_text and AUTO_END in apple_text

    doc_texts = {p: p.read_text() for p in doc_pages}
    # Links may carry an alias ([[Apple Inc|Apple Inc.]]), so match the target stem.
    linked = [p for p, text in doc_texts.items() if f"[[{apple_page.stem}" in text]
    assert linked, "at least one source note should link back to the entity"


def test_manual_notes_survive_rebuild(brain):
    vault: Path = brain.config.vault_dir
    entity_page = next(p for p in (vault / "02 Entities").rglob("*.md") if p.stem.startswith("Apple"))
    original = entity_page.read_text()
    marker = "\nMy own thesis paragraph that must survive.\n"
    entity_page.write_text(original + marker)

    brain.rebuild()

    rebuilt = entity_page.read_text()
    assert marker.strip() in rebuilt
    assert rebuilt.count(AUTO_START) == 1


def test_incremental_second_run_skips(brain):
    reports = brain.run(limit=10)
    assert reports
    assert sum(report.docs_new for report in reports) == 0
    assert sum(report.docs_skipped for report in reports) >= 4


def test_adhoc_ingest(tmp_path, brain):
    note = tmp_path / "adhoc-note.md"
    note.write_text(
        "---\ntitle: Ad hoc note\ndate: 2025-03-01\n---\n\n# Ad hoc note\n\n"
        "Total revenue was $5.0 billion in fiscal 2024.\n",
        encoding="utf-8",
    )
    report = brain.ingest_paths([str(note)], kind="note")
    assert report.docs_new == 1
    titles = [doc["title"] for doc in brain.store.documents(limit=100)]
    assert any("Ad hoc" in title for title in titles)


def test_search_finds_private_note(brain):
    from docbrain.rag.index import HybridSearch

    search = HybridSearch(brain.store, brain.embedder)
    hits = search.search("data center power demand from artificial intelligence", k=5)
    assert hits
    titles = " ".join(hit.title for hit in hits).lower()
    assert "energy" in titles or "power" in titles or "supply chain" in titles
