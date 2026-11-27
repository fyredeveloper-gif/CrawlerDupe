"""Obsidian vault generation.

Everything is plain Markdown with YAML frontmatter and `[[wiki-links]]`:

    01 Sources/<source>/<title>.md   one note per ingested document
    02 Entities/<Type>/<Name>.md     one note per entity, with backlinks + metrics
    03 Metrics/<Metric>.md           cross-document metric history
    04 Maps/*.md                      MOCs: brain map, companies, bridges, metrics

Generated content sits between `<!-- docbrain:auto:start -->` and
`<!-- docbrain:auto:end -->`. Anything you write below that block (## Notes) is
preserved on every rebuild, so the vault stays yours.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .config import Config
from .store import Store
from .utils import (
    atomic_write, first_sentences, humanize_metric, safe_filename, slugify, split_sentences, truncate,
)

AUTO_START = "<!-- docbrain:auto:start -->"
AUTO_END = "<!-- docbrain:auto:end -->"

ENTITY_FOLDER = {
    "company": "Companies",
    "ticker": "Tickers",
    "person": "People",
    "theme": "Themes",
    "location": "Locations",
    "product": "Products",
    "other": "Other",
}
ENTITY_TAG = {
    "company": "company", "ticker": "ticker", "person": "person", "theme": "theme",
    "location": "location", "product": "product", "other": "other",
}
KIND_LABELS = {
    "sec_10k": "10-K annual report",
    "sec_10q": "10-Q quarterly report",
    "sec_8k": "8-K current report",
    "sec_filing": "SEC filing",
    "note": "research note",
    "article": "article",
    "paper": "paper",
    "report": "report",
    "macro_series": "FRED macro series",
    "earnings_transcript": "earnings call transcript",
    "document": "document",
}

_MANAGED_FRONTMATTER = {
    "title", "aliases", "docbrain_id", "source", "kind", "published", "url", "path",
    "tags", "entities", "metrics", "words", "updated", "entity_type", "tickers",
    "doc_count", "first_seen", "last_seen", "type",
}


# --------------------------------------------------------------------------
# small serializers
# --------------------------------------------------------------------------
def yaml_scalar(value: Any) -> str:
    if value is None:
        return '""'
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text == "":
        return '""'
    if re.search(r"[:#\[\]{}&*!|>'\"%@`]", text) or text.strip() != text:
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def yaml_list(values: Iterable[Any]) -> str:
    items = [yaml_scalar(v) for v in values if str(v).strip()]
    return "[" + ", ".join(items) + "]"


def frontmatter_block(data: Mapping[str, Any]) -> str:
    lines = ["---"]
    for key, value in data.items():
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, (list, tuple, set)):
            lines.append(f"{key}: {yaml_list(value)}")
        elif isinstance(value, bool):
            lines.append(f"{key}: {'true' if value else 'false'}")
        else:
            lines.append(f"{key}: {yaml_scalar(value)}")
    lines.append("---")
    return "\n".join(lines)


def merge_note(
    path: Path,
    frontmatter: Mapping[str, Any],
    heading: str,
    auto_body: str,
    default_notes: str = "\n## Notes\n\n_Your own notes go here - this section is preserved on rebuild._\n",
) -> None:
    """Write a note, preserving user frontmatter keys and the text after the auto block."""
    tail = ""
    user_frontmatter: dict[str, Any] = {}
    if path.exists():
        existing = path.read_text(encoding="utf-8", errors="replace")
        if AUTO_END in existing:
            tail = existing.split(AUTO_END, 1)[1]
        if existing.startswith("---"):
            from .parsers.markdown import split_frontmatter

            parsed, _ = split_frontmatter(existing)
            user_frontmatter = {
                k: v for k, v in parsed.items() if k.lower() not in _MANAGED_FRONTMATTER
            }
    else:
        tail = default_notes
    if not tail.strip():
        tail = default_notes

    merged_fm = dict(frontmatter)
    merged_fm.update(user_frontmatter)

    body = (
        f"{frontmatter_block(merged_fm)}\n\n"
        f"# {heading}\n\n"
        f"{AUTO_START}\n"
        f"{auto_body.strip()}\n"
        f"{AUTO_END}\n"
        f"{tail.lstrip(chr(10))}"
    )
    atomic_write(path, body if body.endswith("\n") else body + "\n")


# --------------------------------------------------------------------------
# writer
# --------------------------------------------------------------------------
class VaultWriter:
    def __init__(self, config: Config, store: Store):
        self.config = config
        self.store = store
        vault_cfg = config.get("vault", {})
        self.root = config.vault_dir
        self.sources_dir = self.root / vault_cfg.get("sources_dir", "01 Sources")
        self.entities_dir = self.root / vault_cfg.get("entities_dir", "02 Entities")
        self.metrics_dir = self.root / vault_cfg.get("metrics_dir", "03 Metrics")
        self.maps_dir = self.root / vault_cfg.get("maps_dir", "04 Maps")
        self.map_path = config.data_dir / "vault_map.json"
        self.map: dict[str, str] = self._load_map()

    # -- filename allocation ---------------------------------------------
    def _load_map(self) -> dict[str, str]:
        if self.map_path.exists():
            try:
                return json.loads(self.map_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_map(self) -> None:
        self.map_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(self.map_path, json.dumps(self.map, indent=2, sort_keys=True))

    def _allocate(self, key: str, desired: str, folder: Path, suffix: str = "") -> str:
        """Stable, collision-free filename stem for a document/entity."""
        if key in self.map:
            return self.map[key]
        taken = {v for k, v in self.map.items() if k != key}
        stem = safe_filename(desired) + suffix
        candidate, n = stem, 2
        while candidate in taken or (folder / f"{candidate}.md").exists():
            candidate = f"{stem} ({n})"
            n += 1
        self.map[key] = candidate
        return candidate

    def doc_stem(self, doc: Mapping[str, Any]) -> str:
        date = (doc.get("published_at") or "")[:10]
        title = safe_filename(doc.get("title") or "Untitled", 80)
        desired = f"{date} {title}".strip() if date else title
        folder = self.sources_dir / slugify(doc.get("source") or "unknown")
        return self._allocate(f"doc:{doc['doc_id']}", desired, folder, f" [{doc['doc_id'][:6]}]")

    def entity_stem(self, entity: Mapping[str, Any]) -> str:
        folder = self.entities_dir / ENTITY_FOLDER.get(entity.get("type"), "Other")
        return self._allocate(f"entity:{entity['entity_id']}", entity.get("name") or "Unknown", folder)

    def doc_path(self, doc: Mapping[str, Any]) -> Path:
        return self.sources_dir / slugify(doc.get("source") or "unknown") / f"{self.doc_stem(doc)}.md"

    def entity_path(self, entity: Mapping[str, Any]) -> Path:
        folder = ENTITY_FOLDER.get(entity.get("type"), "Other")
        return self.entities_dir / folder / f"{self.entity_stem(entity)}.md"

    def entity_link(self, entity: Mapping[str, Any], alias: bool = False) -> str:
        stem = self.entity_stem(entity)
        if alias and entity.get("name") and entity["name"] != stem:
            return f"[[{stem}|{entity['name']}]]"
        return f"[[{stem}]]"

    def doc_link(self, doc: Mapping[str, Any]) -> str:
        return f"[[{self.doc_stem(doc)}]]"

    # -- documents --------------------------------------------------------
    def write_document(self, doc_id: str) -> Path | None:
        doc = self.store.get_document(doc_id)
        if not doc:
            return None
        entities = self.store.document_entities(doc_id)
        metrics = self.store.document_metrics(doc_id)
        related = self._related_documents(doc_id, entities)

        fm = {
            "title": doc["title"],
            "docbrain_id": doc["doc_id"],
            "source": doc["source"],
            "kind": doc["kind"],
            "published": doc.get("published_at") or "",
            "url": doc.get("url") or "",
            "path": doc.get("path") or "",
            "tags": ["docbrain/source", f"source/{doc['source']}", f"kind/{doc['kind']}", *doc.get("tags_list", [])],
            "entities": [e["name"] for e in entities[:12]],
            "metrics": len(metrics),
            "words": doc["word_count"],
            "updated": doc["updated_at"],
        }

        parts = [
            self._provenance_callout(doc),
            "## Summary",
            first_sentences(doc["text"], 800) or "_No extractable text._",
            "",
        ]
        if metrics:
            parts += [
                "## Key metrics",
                "| Metric | Value | Period |",
                "| --- | --- | --- |",
            ]
            for metric in metrics[:14]:
                parts.append(
                    f"| {metric['name'].replace('_', ' ')} | {humanize_metric(metric)} | {metric['period'] or '-'} |"
                )
            parts.append("")
        if entities:
            parts += ["## Entities", ""]
            for entity in entities[:18]:
                parts.append(
                    f"- {self.entity_link(entity, alias=True)} — {entity['type']}, {entity['count']} mention(s)"
                )
            parts.append("")
        facts = self._metric_sentences(doc["text"], metrics)
        if facts:
            parts += ["## Extracted facts", *[f"- {fact}" for fact in facts], ""]
        if doc.get("tags_list"):
            parts += ["## Tags", " ".join(f"#{slugify(t)}" for t in doc["tags_list"]), ""]
        if related:
            parts += ["## Related documents", ""]
            for item, shared in related:
                names = ", ".join(e["name"] for e in shared[:4])
                parts.append(f"- {self.doc_link(item)} — {len(shared)} shared entities ({names})")
            parts += [""]
        parts += [
            "## Provenance",
            f"- Source: `{doc['source']}` · kind `{doc['kind']}`",
            f"- Ingested: {doc['ingested_at']} · updated {doc['updated_at']}",
            f"- Words: {doc['word_count']:,}",
        ]
        if doc.get("url"):
            parts.append(f"- Original: <{doc['url']}>")
        if doc.get("path"):
            parts.append(f"- Local file: `{doc['path']}`")

        path = self.doc_path(doc)
        merge_note(path, fm, doc["title"], "\n".join(parts))
        return path

    def _provenance_callout(self, doc: Mapping[str, Any]) -> str:
        label = KIND_LABELS.get(doc.get("kind", ""), doc.get("kind", "document"))
        bits = [f"> [!info] {label}", f"> Source: `{doc['source']}`"]
        if doc.get("published_at"):
            bits.append(f"> Published: {doc['published_at']}")
        if doc.get("url"):
            bits.append(f"> [Open original]({doc['url']})")
        elif doc.get("path"):
            bits.append(f"> File: `{doc['path']}`")
        return "\n".join(bits) + "\n"

    def _metric_sentences(self, text: str, metrics: Sequence[Mapping[str, Any]], limit: int = 8) -> list[str]:
        raw_snippets = [m.get("context") or "" for m in metrics if m.get("context")]
        facts: list[str] = []
        seen: set[str] = set()
        for snippet in raw_snippets:
            for sentence in split_sentences(snippet):
                sentence = sentence.strip(" .") + "."
                key = sentence[:60].lower()
                if key in seen or len(sentence) < 25:
                    continue
                seen.add(key)
                facts.append(truncate(sentence, 320))
                if len(facts) >= limit:
                    return facts
        if not facts:
            return []
        return facts

    def _related_documents(
        self, doc_id: str, entities: Sequence[Mapping[str, Any]], limit: int = 6
    ) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        if not entities:
            return []
        ids = [e["entity_id"] for e in entities[:8]]
        placeholders = ",".join("?" for _ in ids)
        rows = self.store.query(
            f"""SELECT d.doc_id, d.source, d.title, d.published_at, d.kind,
                       COUNT(de.entity_id) AS shared,
                       GROUP_CONCAT(e.name, '||') AS names
                FROM doc_entities de
                JOIN documents d ON d.doc_id = de.doc_id
                JOIN entities e ON e.entity_id = de.entity_id
                WHERE de.entity_id IN ({placeholders}) AND de.doc_id <> ?
                GROUP BY d.doc_id ORDER BY shared DESC, d.published_at DESC LIMIT ?""",
            [*ids, doc_id, limit],
        )
        out = []
        for row in rows:
            names = (row.pop("names") or "").split("||")
            out.append((row, [{"name": n} for n in names if n]))
        return out

    # -- entities ---------------------------------------------------------
    def write_entity(self, entity_id: str) -> Path | None:
        entity = self.store.get_entity(entity_id)
        if not entity:
            return None
        docs = self.store.entity_documents(entity_id, limit=60)
        related = self.store.neighbors(entity_id, limit=8)
        metrics = self.store.query(
            """SELECT m.*, d.title, d.published_at FROM metrics m
               JOIN documents d ON d.doc_id = m.doc_id
               JOIN doc_entities de ON de.doc_id = m.doc_id AND de.entity_id = ?
               ORDER BY COALESCE(m.period, d.published_at) DESC LIMIT 30""",
            (entity_id,),
        )
        dates = [d.get("published_at") for d in docs if d.get("published_at")]
        fm = {
            "title": entity["name"],
            "docbrain_id": entity["entity_id"],
            "type": "entity",
            "entity_type": entity["type"],
            "aliases": [entity["name"]],
            "tickers": [entity["name"]] if entity["type"] == "ticker" else [],
            "tags": ["docbrain/entity", f"entity/{ENTITY_TAG.get(entity['type'], 'other')}"],
            "doc_count": entity.get("doc_count", len(docs)),
            "first_seen": min(dates) if dates else "",
            "last_seen": max(dates) if dates else "",
        }

        parts = [
            f"> {entity['type'].title()} · mentioned in {entity.get('doc_count', len(docs))} document(s)"
            f" · sources: {', '.join(sorted({d['source'] for d in docs})) or 'none'}",
            "",
            "## Snapshot",
            "",
            f"- Documents: **{entity.get('doc_count', len(docs))}**",
        ]
        if dates:
            parts.append(f"- Coverage: {min(dates)} → {max(dates)}")
        if related:
            parts.append(
                "- Strongest connections: "
                + ", ".join(
                    f"{self._entity_link_by_id(r['entity_id'], r['name'], r['type'])} ({r['weight']:g})"
                    for r in related[:5]
                )
            )
        parts.append("")

        if metrics:
            parts += ["## Metrics mentioned", "", "| Metric | Value | Period | Document |", "| --- | --- | --- | --- |"]
            for metric in metrics[:12]:
                doc_label = "[[%s]]" % self._doc_stem_by_id(metric["doc_id"]) if metric.get("doc_id") else "-"
                parts.append(
                    f"| {metric['name'].replace('_', ' ')} | {humanize_metric(metric)} | "
                    f"{metric['period'] or '-'} | {doc_label} |"
                )
            parts.append("")

        parts += ["## Mentions", ""]
        if not docs:
            parts.append("_No documents yet._")
        for doc in docs[:30]:
            snippet = self._mention_snippet(entity, doc["doc_id"])
            label = f"{doc.get('published_at') or doc.get('kind') or ''}".strip()
            line = f"- {self._doc_link_by_id(doc['doc_id'], doc['title'])}"
            line += f" — {doc['source']}, {label}" if label else f" — {doc['source']}"
            if snippet:
                line += f"\n  - _{snippet}_"
            parts.append(line)
        parts.append("")

        if related:
            parts += ["## Related entities", ""]
            for rel in related:
                parts.append(
                    f"- {self._entity_link_by_id(rel['entity_id'], rel['name'], rel['type'])} "
                    f"— `{rel['kind']}` weight {rel['weight']:g}"
                )
            parts += [""]

        path = self.entity_path(entity)
        merge_note(path, fm, entity["name"], "\n".join(parts))
        return path

    def _entity_link_by_id(self, entity_id: str, name: str, etype: str) -> str:
        stem = self.map.get(f"entity:{entity_id}")
        if not stem:
            stem = safe_filename(name)
            self.map[f"entity:{entity_id}"] = stem
        return f"[[{stem}]]"

    def _doc_stem_by_id(self, doc_id: str) -> str:
        stem = self.map.get(f"doc:{doc_id}")
        if stem:
            return stem
        doc = self.store.query_one(
            "SELECT doc_id, title, source, published_at FROM documents WHERE doc_id = ?", (doc_id,)
        )
        if not doc:
            return doc_id
        return self.doc_stem(doc)

    def _doc_link_by_id(self, doc_id: str, title: str = "") -> str:
        return f"[[{self._doc_stem_by_id(doc_id)}]]"

    def _mention_snippet(self, entity: Mapping[str, Any], doc_id: str) -> str:
        doc = self.store.query_one("SELECT text FROM documents WHERE doc_id = ?", (doc_id,))
        if not doc or not doc.get("text"):
            return ""
        text = doc["text"]
        lowered = text.lower()
        needle = (entity.get("name") or "").lower()
        index = lowered.find(needle) if needle else -1
        if index < 0:
            return ""
        boundary = text.rfind(". ", 0, index)
        start = boundary + 2 if boundary >= 0 else 0
        end = text.find(". ", index)
        snippet = text[start: end + 1 if end > 0 else index + 220].strip()
        return truncate(re.sub(r"\s+", " ", snippet), 200)

    # -- metrics index ----------------------------------------------------
    def write_metric(self, name: str) -> Path | None:
        series = self.store.metric_series(name, limit=200)
        if not series:
            return None
        key = f"metric:{name}"
        stem = self.map.get(key) or safe_filename(name.replace("_", " ").title())
        self.map[key] = stem
        path = self.metrics_dir / f"{stem}.md"
        fm = {
            "title": name.replace("_", " ").title(),
            "docbrain_id": name,
            "type": "metric",
            "tags": ["docbrain/metric", f"metric/{slugify(name)}"],
            "observations": len(series),
        }
        parts = [
            f"> Cross-document series for **{name.replace('_', ' ')}** · {len(series)} observation(s)",
            "",
            "## Values over time",
            "",
            "| Period | Value | Document | Source |",
            "| --- | --- | --- | --- |",
        ]
        for row in series[-40:]:
            parts.append(
                f"| {row['period'] or '-'} | {humanize_metric(row)} | "
                f"{self._doc_link_by_id(row['doc_id'], row.get('title', ''))} | {row.get('source', '')} |"
            )
        parts += ["", "## Companies reporting this metric", ""]
        companies = self.store.query(
            """SELECT DISTINCT e.entity_id, e.name, e.type FROM metrics m
               JOIN doc_entities de ON de.doc_id = m.doc_id
               JOIN entities e ON e.entity_id = de.entity_id
               WHERE m.name = ? AND e.type IN ('company', 'ticker') LIMIT 20""",
            (name,),
        )
        for company in companies:
            parts.append(f"- {self._entity_link_by_id(company['entity_id'], company['name'], company['type'])}")
        merge_note(path, fm, name.replace("_", " ").title(), "\n".join(parts))
        return path

    # -- maps -------------------------------------------------------------
    def write_maps(self) -> list[Path]:
        written = []
        written.append(self._write_brain_map())
        written.append(self._write_companies_map())
        written.append(self._write_bridges_map())
        written.append(self._write_metrics_map())
        written.append(self._write_vault_readme())
        written.append(self._write_obsidian_config())
        return [p for p in written if p]

    def _write_brain_map(self) -> Path:
        stats = self.store.stats()
        recent = self.store.recent_documents(12)
        top_companies = self.store.entities(limit=12, entity_type="company", min_docs=1)
        top_themes = self.store.entities(limit=12, entity_type="theme", min_docs=1)
        sources = self.store.source_counts()

        parts = [
            "> Auto-generated map of the whole brain. Start here, then follow the links.",
            "",
            "## Corpus",
            "",
            f"- **{stats['documents']:,}** documents · **{stats['words']:,}** words · "
            f"**{stats['entities']:,}** entities · **{stats['relations']:,}** graph edges",
            f"- **{stats['metrics']:,}** extracted metrics across **{stats['chunks']:,}** retrieval chunks",
            "",
            "## Sources",
            "",
            "| Source | Documents | Words | Updated |",
            "| --- | --- | --- | --- |",
        ]
        for row in sources:
            parts.append(f"| `{row['source']}` | {row['docs']} | {int(row['words'] or 0):,} | {row['updated']} |")
        parts += ["", "## Recent documents", ""]
        for doc in recent:
            parts.append(f"- {self._doc_link_by_id(doc['doc_id'], doc['title'])} — {doc['source']}, "
                         f"{doc.get('published_at') or 'undated'}")
        parts += ["", "## Key companies", ""]
        for entity in top_companies:
            parts.append(f"- {self.entity_link(entity, alias=True)} — {entity['doc_count']} doc(s)")
        if not top_companies:
            parts.append("_None yet._")
        parts += ["", "## Themes", ""]
        for entity in top_themes:
            parts.append(f"- {self.entity_link(entity, alias=True)} — {entity['doc_count']} doc(s)")
        parts += [
            "",
            "## How this vault is organized",
            "",
            "- `01 Sources/` — one note per ingested document (public filings and private notes side by side)",
            "- `02 Entities/` — companies, tickers, people, themes; backlinks to every mention",
            "- `03 Metrics/` — one note per metric with its cross-document history",
            "- `04 Maps/` — these MOCs, including [[Public vs Private Bridges]]",
            "",
            "Open Obsidian's graph view to see the same structure the dashboard draws.",
        ]
        path = self.maps_dir / "Brain Map.md"
        fm = {"title": "Brain Map", "type": "moc", "tags": ["docbrain/map"], "updated": stats["last_update"]}
        merge_note(path, fm, "Brain Map", "\n".join(parts))
        return path

    def _write_companies_map(self) -> Path:
        companies = self.store.entities(limit=200, entity_type="company", min_docs=1)
        parts = ["> Every company in the brain, ordered by coverage.", ""]
        parts += ["| Company | Documents | Sources |", "| --- | --- | --- |"]
        for company in companies:
            docs = self.store.entity_documents(company["entity_id"], limit=50)
            parts.append(
                f"| {self.entity_link(company, alias=True)} | {company['doc_count']} | "
                f"{', '.join(sorted({d['source'] for d in docs}))} |"
            )
        if not companies:
            parts.append("| _No companies yet_ | - | - |")
        path = self.maps_dir / "Companies.md"
        merge_note(path, {"title": "Companies", "type": "moc", "tags": ["docbrain/map"]}, "Companies", "\n".join(parts))
        return path

    def _write_bridges_map(self) -> Path:
        from .rag.chat import BrainChat

        chat = BrainChat(self.config, store=self.store)
        bridges = chat.bridges(limit=40)
        parts = [
            "> [!tip] The point of this system",
            "> These entities appear in **both** public filings and private research.",
            "> Each row is a place where your own notes touch disclosed market data.",
            "",
            "| Entity | Type | Documents | Sources |",
            "| --- | --- | --- | --- |",
        ]
        for bridge in bridges:
            parts.append(
                f"| {self._entity_link_by_id(bridge['entity_id'], bridge['name'], bridge['type'])} "
                f"| {bridge['type']} | {bridge['doc_count']} | {', '.join(bridge['sources'])} |"
            )
        if not bridges:
            parts.append("| _No cross-source entities yet — ingest SEC filings and local notes_ | - | - | - |")
        path = self.maps_dir / "Public vs Private Bridges.md"
        merge_note(
            path,
            {"title": "Public vs Private Bridges", "type": "moc", "tags": ["docbrain/map"]},
            "Public vs Private Bridges",
            "\n".join(parts),
        )
        return path

    def _write_metrics_map(self) -> Path:
        metrics = self.store.metric_names()
        parts = ["> Every metric extracted across the corpus.", ""]
        parts += ["| Metric | Observations | Documents | Latest period |", "| --- | --- | --- | --- |"]
        for metric in metrics:
            stem = safe_filename(metric["name"].replace("_", " ").title())
            self.map.setdefault(f"metric:{metric['name']}", stem)
            parts.append(
                f"| [[{stem}]] | {metric['n']} | {metric['docs']} | {metric['latest'] or '-'} |"
            )
        if not metrics:
            parts.append("| _No metrics yet_ | - | - | - |")
        path = self.maps_dir / "Metrics.md"
        merge_note(path, {"title": "Metrics", "type": "moc", "tags": ["docbrain/map"]}, "Metrics", "\n".join(parts))
        return path

    def _write_vault_readme(self) -> Path:
        path = self.root / "README.md"
        body = """This vault is generated by **docbrain** from your local documents and public filings.

| Folder | Contents |
| --- | --- |
| `01 Sources/` | One note per document, grouped by crawler. Public filings and private notes live together. |
| `02 Entities/` | Companies, tickers, people, themes, locations. Each note lists every mention with backlinks. |
| `03 Metrics/` | Revenue, margins, headcount and other extracted numbers, with their document trail. |
| `04 Maps/` | Entry points: Brain Map, Companies, Metrics, Public vs Private Bridges. |

## Editing safely

Each note has an auto-generated block:

```
<!-- docbrain:auto:start -->
... regenerated on every crawl ...
<!-- docbrain:auto:end -->
```

Everything **below** the block (the `## Notes` section) and any custom frontmatter
keys you add are preserved. Keep your thinking there.

Start at [[Brain Map]].
"""
        atomic_write(path, body)
        return path

    def _write_obsidian_config(self) -> Path:
        """Color-code the graph so filings, notes and entities are distinguishable."""
        config_dir = self.root / ".obsidian"
        config_dir.mkdir(parents=True, exist_ok=True)
        graph = {
            "colorGroups": [
                {"query": "tag:#source/sec_edgar", "color": {"a": 1, "rgb": 14701138}},
                {"query": "tag:#source/local_folder", "color": {"a": 1, "rgb": 5410655}},
                {"query": "tag:#docbrain/entity", "color": {"a": 1, "rgb": 14668988}},
                {"query": "tag:#docbrain/metric", "color": {"a": 1, "rgb": 16096779}},
            ],
            "showTags": False,
            "showOrphans": True,
        }
        path = config_dir / "graph.json"
        if not path.exists():
            atomic_write(path, json.dumps(graph, indent=2))
        return path

    # -- pruning ----------------------------------------------------------
    def prune(self) -> int:
        """Remove generated notes for rows that no longer exist.

        A note is deleted only when its entire body is still the untouched
        template. If you added anything under `## Notes`, the file is kept so
        your writing is never lost.
        """
        live_docs = {r["doc_id"] for r in self.store.query("SELECT doc_id FROM documents")}
        live_entities = {r["entity_id"] for r in self.store.query("SELECT entity_id FROM entities")}
        live_metrics = {r["name"] for r in self.store.metric_names()}
        # Safety: never prune against an empty brain (wrong db path, failed crawl).
        if not live_docs and not live_entities:
            return 0
        from .parsers.markdown import split_frontmatter

        removed = 0
        for folder in (self.sources_dir, self.entities_dir, self.metrics_dir):
            if not folder.exists():
                continue
            for path in folder.rglob("*.md"):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if AUTO_START not in text or AUTO_END not in text:
                    continue  # a hand-written note; never touch it
                frontmatter, _ = split_frontmatter(text)
                key = str(frontmatter.get("docbrain_id") or "")
                if not key or key in live_docs or key in live_entities or key in live_metrics:
                    continue
                tail = text.split(AUTO_END, 1)[1]
                if "Your own notes go here" not in tail:
                    continue  # edited by the user: keep it
                path.unlink()
                for prefix in ("doc:", "entity:", "metric:"):
                    self.map.pop(f"{prefix}{key}", None)
                removed += 1
        return removed

    # -- orchestration ----------------------------------------------------
    def write_all(self) -> dict[str, int]:
        docs = self.store.query("SELECT doc_id, title, source, published_at FROM documents")
        for doc in docs:
            self.write_document(doc["doc_id"])
        for entity in self.store.entities(limit=100000):
            self.write_entity(entity["entity_id"])
        for metric in self.store.metric_names():
            self.write_metric(metric["name"])
        self.write_maps()
        pruned = self.prune()
        self._save_map()
        return {
            "documents": len(docs),
            "entities": self.store.query_one("SELECT COUNT(*) AS n FROM entities")["n"],
            "metrics": len(self.store.metric_names()),
            "pruned": pruned,
        }

    def write_touched(self, doc_ids: Iterable[str], entity_ids: Iterable[str]) -> dict[str, int]:
        docs_written = 0
        for doc_id in doc_ids:
            if self.write_document(doc_id):
                docs_written += 1
        entities_written = 0
        for entity_id in entity_ids:
            if self.write_entity(entity_id):
                entities_written += 1
        self.write_maps()
        pruned = self.prune()
        self._save_map()
        return {"documents": docs_written, "entities": entities_written, "pruned": pruned}
