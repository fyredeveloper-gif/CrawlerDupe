"""Local research repository crawler.

Walks one or more folders and ingests Markdown notes, plain text, PDFs and saved
web pages. File identity is the relative path, so editing a note updates the same
document (and its vault page) rather than duplicating it.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from ..models import Entity, Metric, RawDoc
from ..parsers import parse_bytes
from ..parsers.markdown import split_frontmatter
from .base import BaseCrawler

_EXT_KIND = {
    ".md": "note", ".markdown": "note", ".mdx": "note",
    ".txt": "note", ".pdf": "paper", ".html": "article", ".htm": "article",
}
_HASHTAG_RE = re.compile(r"(?<!\w)#([A-Za-z][\w\-/]{2,40})")
_TAG_SPLIT_RE = re.compile(r"[,\s]+")


class LocalFolderCrawler(BaseCrawler):
    name = "local_folder"
    description = "Ingest a local research repository (Markdown, text, PDF, saved HTML)."
    defaults = {
        "paths": [],
        "extensions": [".md", ".markdown", ".txt", ".pdf", ".html", ".htm"],
        "include": [],
        "exclude": ["**/.obsidian/**", "**/node_modules/**", "**/.git/**"],
        "default_kind": "note",
        "tags": ["private"],
        "max_file_mb": 40,
        "follow_symlinks": False,
    }

    def crawl(self) -> Iterator[RawDoc]:
        paths = [Path(p).expanduser() for p in (self.param("paths") or [])]
        if not paths:
            self.log.warning("local_folder has no paths configured; nothing to ingest")
            return
        resolved: list[Path] = []
        for path in paths:
            path = path if path.is_absolute() else (self.config.root / path)
            if not path.exists():
                self.log.warning("local_folder path does not exist: %s", path)
                continue
            resolved.extend([path] if path.is_file() else sorted(self._iter_files(path)))

        seen: set[str] = set()
        for file_path in resolved:
            key = str(file_path.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                raw = self._ingest(file_path)
            except Exception as exc:
                self.log.warning("skipping %s: %s", file_path, exc)
                continue
            if raw and raw.text.strip():
                yield raw

    # -- traversal --------------------------------------------------------
    def _iter_files(self, root: Path) -> Iterator[Path]:
        extensions = {e.lower() for e in self.param("extensions", [])}
        include = [p for p in self.param("include", []) if p]
        exclude = [p for p in self.param("exclude", []) if p]
        vault = self.config.vault_dir.resolve()
        data = self.config.data_dir.resolve()

        for dirpath, dirnames, filenames in os.walk(root, followlinks=bool(self.param("follow_symlinks", False))):
            current = Path(dirpath)
            resolved = current.resolve()
            if resolved == vault or vault in resolved.parents or resolved == data or data in resolved.parents:
                dirnames[:] = []
                continue
            dirnames[:] = sorted(
                d for d in dirnames
                if not d.startswith(".") and d not in {"node_modules", "__pycache__", ".git"}
            )
            for filename in sorted(filenames):
                if filename.startswith("."):
                    continue
                path = current / filename
                if path.suffix.lower() not in extensions:
                    continue
                rel = path.relative_to(root).as_posix() if root in path.parents else path.as_posix()
                if include and not any(fnmatch.fnmatch(rel, pat) or pat in rel for pat in include):
                    continue
                if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(path.as_posix(), pat) for pat in exclude):
                    continue
                yield path

    # -- per file ---------------------------------------------------------
    def _ingest(self, path: Path) -> RawDoc | None:
        max_bytes = int(float(self.param("max_file_mb", 40)) * 1024 * 1024)
        size = path.stat().st_size
        if size > max_bytes:
            raise ValueError(f"file exceeds max_file_mb ({size / 1e6:.1f} MB)")
        if size == 0:
            return None

        data = path.read_bytes()
        digest = hashlib.sha1(data).hexdigest()
        parsed = parse_bytes(data, path.name, max_chars=self.config.max_chars_per_doc)
        frontmatter: dict[str, Any] = {}
        if path.suffix.lower() in (".md", ".markdown", ".mdx"):
            fm, _ = split_frontmatter(data.decode("utf-8", errors="replace"))
            frontmatter = fm
            if not parsed.title:
                parsed.title = str(fm.get("title") or "")

        published = self._published_at(frontmatter, path, parsed.metadata)
        title = self._title(path, parsed.title, frontmatter, parsed.text)
        kind = str(frontmatter.get("type") or frontmatter.get("kind") or "").strip() or _EXT_KIND.get(
            path.suffix.lower(), self.param("default_kind", "note")
        )
        tags = self._tags(frontmatter, parsed.text)
        entities = self._frontmatter_entities(frontmatter)

        return RawDoc(
            source=self.name,
            external_id=self._relative_id(path),
            title=title,
            text=parsed.text,
            path=str(path),
            published_at=published,
            kind=kind,
            metadata={
                "parser": parsed.metadata.get("parser", path.suffix.lstrip(".")),
                "sha1": digest,
                "size_bytes": size,
                "mtime": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "frontmatter": frontmatter,
                "truncated": parsed.truncated,
                **{k: v for k, v in parsed.metadata.items() if k.startswith("page")},
            },
            tags=tags,
            entities=entities,
        )

    def _relative_id(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.config.root).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    def _title(self, path: Path, parsed_title: str, frontmatter: dict[str, Any], text: str) -> str:
        for candidate in (frontmatter.get("title"), parsed_title):
            if candidate and str(candidate).strip():
                return str(candidate).strip()
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        if 10 <= len(first_line) <= 120:
            return first_line.strip("# ").strip()
        return path.stem.replace("-", " ").replace("_", " ").strip().title()

    def _published_at(self, frontmatter: dict[str, Any], path: Path, meta: dict[str, Any]) -> str:
        for key in ("date", "published", "published_at", "created", "updated", "last_modified"):
            if frontmatter.get(key):
                return str(frontmatter[key])
        if meta.get("published"):
            return str(meta["published"])
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d")

    def _tags(self, frontmatter: dict[str, Any], text: str) -> list[str]:
        tags: list[str] = []
        raw = frontmatter.get("tags") or frontmatter.get("tag") or []
        if isinstance(raw, str):
            tags.extend(t for t in _TAG_SPLIT_RE.split(raw) if t)
        elif isinstance(raw, (list, tuple)):
            tags.extend(str(t) for t in raw if t)
        for key in ("topic", "topics", "sector", "themes"):
            value = frontmatter.get(key)
            if isinstance(value, str):
                tags.extend(t for t in _TAG_SPLIT_RE.split(value) if t)
            elif isinstance(value, (list, tuple)):
                tags.extend(str(t) for t in value)
        inline = _HASHTAG_RE.findall(text[:20000])
        tags.extend(inline[:10])
        tags.extend(str(t) for t in self.param("tags", []) if t)
        cleaned = []
        for tag in tags:
            tag = re.sub(r"[^\w\-/]", "-", tag.strip()).strip("-").lower()
            if tag and tag not in cleaned:
                cleaned.append(tag)
        return cleaned[:20]

    def _frontmatter_entities(self, frontmatter: dict[str, Any]) -> list[Entity]:
        """Let notes declare entities explicitly: companies: [Apple, TSMC]."""
        out: list[Entity] = []
        mapping = {
            "companies": "company", "company": "company", "tickers": "ticker",
            "ticker": "ticker", "people": "person", "person": "person",
            "themes": "theme", "products": "product",
        }
        for key, etype in mapping.items():
            value = frontmatter.get(key)
            values = value if isinstance(value, (list, tuple)) else ([value] if value else [])
            for item in values:
                name = str(item).strip()
                if not name:
                    continue
                if etype == "company" and name.isupper() and 1 <= len(name) <= 5:
                    etype_use = "ticker"
                else:
                    etype_use = etype
                out.append(Entity(name=name, type=etype_use, salience=3.0))
        return out

    def enrich(self, raw: RawDoc) -> RawDoc:
        """Use declared frontmatter metrics if present (metrics: {revenue: 123e9})."""
        declared = (raw.metadata.get("frontmatter") or {}).get("metrics")
        if isinstance(declared, dict):
            for key, value in declared.items():
                try:
                    numeric = float(str(value).replace(",", "").replace("$", ""))
                except (TypeError, ValueError):
                    continue
                unit = "%" if numeric < 1 and "margin" in str(key) else "USD"
                raw.metrics.append(
                    Metric(name=str(key).strip().lower().replace(" ", "_"), value=numeric, unit=unit,
                           raw=str(value), context=f"Declared in note frontmatter: {key}: {value}")
                )
        return raw
