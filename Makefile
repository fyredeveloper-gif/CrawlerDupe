PY ?= python3
VENV := .venv
BIN := $(VENV)/bin
ifeq ($(OS),Windows_NT)
	BIN := $(VENV)/Scripts
endif

.PHONY: help setup install demo crawl serve test clean-data rebuild

help:
	@echo "make setup      create .venv and install dependencies"
	@echo "make demo       init the brain and ingest the sample corpus"
	@echo "make crawl      crawl everything enabled in config/crawlers.toml"
	@echo "make serve      Streamlit dashboard on http://localhost:8501"
	@echo "make test       run the test suite"
	@echo "make rebuild    rebuild graph + Obsidian vault"
	@echo "make clean-data delete data/ and vault/ (generated only)"

setup: $(BIN)/python
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -r requirements.txt

$(BIN)/python:
	$(PY) -m venv $(VENV)

install: setup

demo: setup
	$(BIN)/python -m docbrain init
	$(BIN)/python -m docbrain crawl --all

crawl:
	$(BIN)/python -m docbrain crawl --all

rebuild:
	$(BIN)/python -m docbrain rebuild

serve:
	$(BIN)/python -m docbrain serve

test: setup
	$(BIN)/python -m pip install -q pytest
	$(BIN)/python -m pytest -q

clean-data:
	rm -rf data vault
