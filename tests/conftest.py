"""Shared fixtures: an isolated brain built from the bundled sample corpus."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docbrain.config import load_config  # noqa: E402
from docbrain.crawlers.base import CrawlContext  # noqa: E402
from docbrain.pipeline import Pipeline  # noqa: E402
from docbrain.store import Store  # noqa: E402

SAMPLES = ROOT / "samples"


@pytest.fixture(scope="session")
def sample_root() -> Path:
    return SAMPLES


@pytest.fixture()
def crawl_ctx(tmp_path: Path) -> CrawlContext:
    """Config + store in a temp root, for testing crawlers in isolation."""
    config = load_config(root=tmp_path)
    config.ensure_dirs()
    store = Store(config.db_path)
    yield CrawlContext(config=config, store=store, logger=logging.getLogger("test"))
    store.close()


@pytest.fixture()
def brain(tmp_path: Path) -> Pipeline:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "settings.toml").write_text(
        "[search]\nembed_backend = \"hashing\"\nembed_dim = 256\n[llm]\nbackend = \"extractive\"\n"
    )
    (config_dir / "crawlers.toml").write_text(
        f"""
[crawler.local_folder]
enabled = true
paths = ["{SAMPLES / 'research'}", "{SAMPLES / 'web'}"]
tags = ["private"]

[crawler.sec_edgar]
enabled = true
offline = true
offline_dir = "{SAMPLES / 'sec'}"
forms = ["10-K", "8-K", "10-Q"]
max_filings = 10
"""
    )
    config = load_config(root=tmp_path)
    config.ensure_dirs()
    pipeline = Pipeline(config)
    pipeline.run(limit=10)
    yield pipeline
    pipeline.close()
