"""Configuration loading.

Values come from (lowest to highest precedence):
  1. built-in DEFAULTS
  2. config/settings.toml (or $DOCBRAIN_CONFIG)
  3. DOCBRAIN_* environment variables for the common knobs
"""

from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any, Iterator, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict[str, Any] = {
    "paths": {
        "data_dir": "data",
        "vault_dir": "vault",
        "db_path": "",  # derived: <data_dir>/brain.db
    },
    "ingest": {
        "chunk_chars": 1200,
        "chunk_overlap": 200,
        "max_chars_per_doc": 400_000,
        "max_docs_per_run": 200,
    },
    "http": {
        "user_agent": "docbrain/0.1 (local research assistant)",
        "sec_user_agent": "",
        "timeout": 30,
        "min_delay": 0.2,
    },
    "search": {
        "embed_backend": "hashing",
        "embed_model": "all-MiniLM-L6-v2",
        "embed_dim": 512,
        "default_k": 8,
    },
    "llm": {
        "backend": "extractive",
        "model": "llama3.1:8b",
        "base_url": "http://localhost:11434",
        "temperature": 0.2,
        "num_ctx": 8192,
    },
    "extract": {
        "max_entities_per_doc": 40,
        "co_mention_window": 12,
        "watchlist_tickers": [],
    },
    "vault": {
        "sources_dir": "01 Sources",
        "entities_dir": "02 Entities",
        "metrics_dir": "03 Metrics",
        "maps_dir": "04 Maps",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve(path: str | Path, root: Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


class Section(Mapping[str, Any]):
    """Read-only view with attribute and dotted access: cfg.search.embed_backend."""

    def __init__(self, data: Mapping[str, Any], path: str = ""):
        self._data = data
        self._path = path

    def __getattr__(self, key: str) -> Any:
        try:
            value = self._data[key]
        except KeyError as exc:
            where = f"{self._path}.{key}" if self._path else key
            raise KeyError(f"Missing config value: {where}") from exc
        return Section(value, f"{self._path}.{key}" if self._path else key) if isinstance(value, dict) else value

    def __getitem__(self, key: str) -> Any:
        return self.__getattr__(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        value = self._data.get(key, default)
        return Section(value, f"{self._path}.{key}") if isinstance(value, dict) else value

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(dict(self._data))


class Config(Section):
    def __init__(self, data: dict[str, Any], root: Path, source: Path | None = None):
        super().__init__(data, "")
        self.root = root
        self.source = source
        self.data_dir = _resolve(data["paths"]["data_dir"], root)
        self.vault_dir = _resolve(data["paths"]["vault_dir"], root)
        db_path = data["paths"].get("db_path") or ""
        self.db_path = _resolve(db_path, root) if db_path else self.data_dir / "brain.db"
        self.cache_dir = self.data_dir / "cache"
        self.crawlers_config_path = root / "config" / "crawlers.toml"

    # -- convenience -------------------------------------------------------
    @property
    def chunk_chars(self) -> int:
        return int(self._data["ingest"]["chunk_chars"])

    @property
    def chunk_overlap(self) -> int:
        return int(self._data["ingest"]["chunk_overlap"])

    @property
    def max_chars_per_doc(self) -> int:
        return int(self._data["ingest"]["max_chars_per_doc"])

    @property
    def max_docs_per_run(self) -> int:
        return int(self._data["ingest"]["max_docs_per_run"])

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.cache_dir, self.vault_dir):
            path.mkdir(parents=True, exist_ok=True)

    def crawler_configs(self) -> dict[str, dict[str, Any]]:
        """Read config/crawlers.toml -> {name: params}.

        Falls back to config/crawlers.example.toml so a fresh clone can run the
        demo before the user copies anything.
        """
        path = self.crawlers_config_path
        if not path.exists():
            path = self.root / "config" / "crawlers.example.toml"
        if not path.exists():
            return {}
        try:
            with path.open("rb") as fh:
                raw = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid TOML in {path}: {exc}") from exc
        crawlers = raw.get("crawler", raw)
        return {name: dict(params or {}) for name, params in crawlers.items() if isinstance(params, dict)}

def _load_dotenv(root: Path) -> None:
    """Read KEY=VALUE pairs from `.env` without overwriting real environment vars."""
    path = root / ".env"
    if not path.exists():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | Path | None = None, root: Path | None = None) -> Config:
    root = (root or PROJECT_ROOT).resolve()
    _load_dotenv(root)
    candidates = []
    if path:
        candidates.append(Path(path))
    elif os.environ.get("DOCBRAIN_CONFIG"):
        candidates.append(Path(os.environ["DOCBRAIN_CONFIG"]))
    else:
        candidates.extend([root / "config" / "settings.toml", root / "config" / "settings.example.toml"])

    data = copy.deepcopy(DEFAULTS)
    used: Path | None = None
    for candidate in candidates:
        candidate = _resolve(candidate, root)
        if candidate.exists():
            with candidate.open("rb") as fh:
                data = _deep_merge(data, tomllib.load(fh))
            used = candidate
            break

    env_map = {
        "DOCBRAIN_DATA_DIR": ("paths", "data_dir"),
        "DOCBRAIN_VAULT_DIR": ("paths", "vault_dir"),
        "DOCBRAIN_SEC_USER_AGENT": ("http", "sec_user_agent"),
        "DOCBRAIN_USER_AGENT": ("http", "user_agent"),
        "DOCBRAIN_LLM_BACKEND": ("llm", "backend"),
        "DOCBRAIN_LLM_MODEL": ("llm", "model"),
        "DOCBRAIN_LLM_BASE_URL": ("llm", "base_url"),
        "DOCBRAIN_EMBED_BACKEND": ("search", "embed_backend"),
        "DOCBRAIN_EMBED_MODEL": ("search", "embed_model"),
    }
    for env_key, (section, key) in env_map.items():
        value = os.environ.get(env_key)
        if value:
            data.setdefault(section, {})[key] = value

    return Config(data, root, used)
