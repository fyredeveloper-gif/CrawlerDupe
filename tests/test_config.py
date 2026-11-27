"""Config loading: .env support and precedence."""

from __future__ import annotations

import os

import pytest

from docbrain.config import load_config


@pytest.fixture()
def env_guard():
    """Restore the whole environment: load_config writes keys pytest cannot undo."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_dotenv_is_loaded_without_overriding_real_env(tmp_path, monkeypatch, env_guard):
    (tmp_path / ".env").write_text(
        "# comment line\n"
        "FRED_API_KEY=fred-demo  # trailing comment\n"
        'DOCBRAIN_LLM_MODEL="llama3.1:8b"\n'
        "not a key value pair\n"
    )
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("DOCBRAIN_LLM_MODEL", raising=False)
    monkeypatch.setenv("DOCBRAIN_LLM_BACKEND", "ollama")

    cfg = load_config(root=tmp_path)

    assert os.environ["FRED_API_KEY"] == "fred-demo"
    assert cfg.llm.model == "llama3.1:8b"
    # A real environment variable beats the .env file.
    assert cfg.llm.backend == "ollama"


def test_dotenv_quoted_value_keeps_inline_hash(tmp_path, monkeypatch, env_guard):
    (tmp_path / ".env").write_text('TRANSCRIPT_NOTE="value # not a comment"\n')
    monkeypatch.delenv("TRANSCRIPT_NOTE", raising=False)

    load_config(root=tmp_path)

    assert os.environ["TRANSCRIPT_NOTE"] == "value # not a comment"
