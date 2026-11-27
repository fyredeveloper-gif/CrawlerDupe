"""Crawler discovery.

Three sources, in increasing priority:
  1. built-in crawlers (local_folder, sec_edgar, rss)
  2. every `*.py` under `plugins/` exposing a BaseCrawler subclass or `CRAWLER`
  3. installed packages advertising the `docbrain.crawlers` entry-point group

A broken plugin is logged and skipped; it never stops the run.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import inspect
import logging
import sys
from pathlib import Path
from typing import Any

from ..config import Config
from .base import BaseCrawler, CrawlContext

PLUGIN_ERRORS: list[str] = []


def _plugin_dir(config: Config) -> Path:
    return config.root / "plugins"


def load_plugins(config: Config, logger: logging.Logger | None = None) -> dict[str, type[BaseCrawler]]:
    log = logger or logging.getLogger("docbrain")
    found: dict[str, type[BaseCrawler]] = {}
    PLUGIN_ERRORS.clear()
    directory = _plugin_dir(config)
    if not directory.exists():
        return found
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        module_name = f"docbrain_plugin_{path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if not spec or not spec.loader:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except Exception as exc:
            message = f"plugin {path.name} failed to load: {type(exc).__name__}: {exc}"
            log.warning(message)
            PLUGIN_ERRORS.append(message)
            continue

        candidates: list[type[BaseCrawler]] = []
        declared = getattr(module, "CRAWLER", None)
        if inspect.isclass(declared) and issubclass(declared, BaseCrawler):
            candidates.append(declared)
        for obj in vars(module).values():
            if (
                inspect.isclass(obj)
                and issubclass(obj, BaseCrawler)
                and obj is not BaseCrawler
                and obj.__module__ == module_name
                and obj not in candidates
            ):
                candidates.append(obj)
        for cls in candidates:
            name = cls.name or path.stem
            if not cls.name:
                cls.name = name
            found[name] = cls
            log.debug("loaded plugin crawler %s from %s", name, path.name)
    return found


def load_entry_points(logger: logging.Logger | None = None) -> dict[str, type[BaseCrawler]]:
    log = logger or logging.getLogger("docbrain")
    found: dict[str, type[BaseCrawler]] = {}
    try:
        entries = importlib.metadata.entry_points()
        selected = entries.select(group="docbrain.crawlers") if hasattr(entries, "select") else entries.get("docbrain.crawlers", [])
        for entry in selected:
            try:
                cls = entry.load()
                if inspect.isclass(cls) and issubclass(cls, BaseCrawler):
                    found[cls.name or entry.name] = cls
            except Exception as exc:  # pragma: no cover - third-party plugins
                log.warning("entry point %s failed: %s", entry.name, exc)
    except Exception:
        return found
    return found


def discover_crawlers(config: Config, logger: logging.Logger | None = None) -> dict[str, type[BaseCrawler]]:
    from . import BUILTIN

    available = dict(BUILTIN)
    available.update(load_entry_points(logger))
    available.update(load_plugins(config, logger))
    return available


def build_crawler(name: str, params: dict[str, Any], ctx: CrawlContext) -> BaseCrawler:
    available = discover_crawlers(ctx.config, ctx.logger)
    if name not in available:
        known = ", ".join(sorted(available)) or "none"
        raise KeyError(f"Unknown crawler {name!r}. Available: {known}")
    return available[name](params, ctx)


def crawler_catalog(config: Config, logger: logging.Logger | None = None) -> list[dict[str, Any]]:
    """Metadata for the CLI and dashboard."""
    configured = config.crawler_configs()
    catalog = []
    for name, cls in sorted(discover_crawlers(config, logger).items()):
        params = configured.get(name, {})
        catalog.append(
            {
                "name": name,
                "description": cls.description,
                "enabled": bool(params.get("enabled", bool(params))),
                "configured": name in configured,
                "defaults": cls.defaults,
                "params": params,
                "module": cls.__module__,
            }
        )
    return catalog
