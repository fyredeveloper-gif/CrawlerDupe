# docbrain

Local-first document intelligence and a knowledge graph over **public filings** and **private research**.

docbrain crawls SEC 10-K / 10-Q / 8-K filings, FRED macro series and earnings-call transcripts,
plus your own folders of PDFs, Markdown notes and saved articles. It extracts entities and financial
metrics and writes everything into a clean
Obsidian vault with bidirectional `[[wiki-links]]`. A local hybrid search + chat interface answers
questions across both corpora, and a Streamlit dashboard shows crawler status, processed documents,
and the graph itself.

No cloud services and no telemetry. (The only optional credential is a free FRED API key.)
The brain is one SQLite file and one folder of Markdown on your machine.

---

## What you get

| Requirement | Implementation |
| --- | --- |
| Multi-source ingestion | `crawlers/local_folder.py` (PDF, Markdown, text, saved HTML), `crawlers/sec_edgar.py` (10-K/10-Q/8-K by ticker or EDGAR full-text search), `crawlers/fred.py` (macro series as metrics), `crawlers/earnings_transcripts.py` (prepared remarks + Q&A), `crawlers/rss.py` |
| Plugin crawler architecture | `BaseCrawler` contract + auto-discovery of `plugins/*.py` and `docbrain.crawlers` entry points |
| Structured extraction | companies, tickers, people, themes, locations + financial metrics with units, periods and source sentences |
| Obsidian brain | `vault.py` writes source notes, entity notes, metric histories and MOCs; every link is bidirectional |
| Local RAG / chat | SQLite FTS5 (BM25) + embeddings fused with RRF; Ollama / llama.cpp / LM Studio or a zero-model extractive fallback |
| Local dashboard | Streamlit: overview, crawler runner, document browser, interactive graph, chat with citations and public↔private bridges |
| Local-first storage | SQLite + Markdown only; https requests happen only when a crawler runs |

---

## Quickstart (5 minutes, works offline)

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                     # optional: gives you the `docbrain` command

docbrain init                        # config/, data/, vault/
docbrain crawl --all                 # ingests the bundled sample corpus
docbrain stats
docbrain ask "How does AI data center capex connect to energy demand?"
docbrain serve                       # dashboard at http://localhost:8501
```

Then open the generated `vault/` folder in Obsidian and start at **Brain Map**.

The sample corpus is synthetic and ships with the repo:

| Path | What it exercises |
| --- | --- |
| `samples/sec/*.htm` | SEC crawler offline mode, 10-K and 8-K parsing, filing metrics |
| `samples/research/**` | Markdown frontmatter, inline `#tags`, `[[wiki-links]]`, declared companies/tickers |
| `samples/web/*.html` | saved article dump, boilerplate stripping, published-date metadata |
| `samples/fred/*.json` | FRED offline mode, unit normalization, macro metrics |
| `samples/transcripts/*.md` | earnings-call structure, participants, guidance numbers |

`config/crawlers.example.toml` ships with `offline = true` for EDGAR and FRED, so the first run
needs no network access or API key. The files are **fixtures, not real filings** (see `samples/sec/README.md`).

Without installing the package, use `python -m docbrain ...` everywhere.

---

## Directory structure

```
.
├── README.md
├── Makefile
├── pyproject.toml
├── requirements.txt / requirements-dev.txt
├── .env.example
├── config/
│   ├── settings.example.toml        # all tunables, with defaults
│   └── crawlers.example.toml        # enable/configure crawler instances
├── docbrain/
│   ├── cli.py                       # init, crawl, ingest, search, ask, rebuild, reindex, stats, serve, doctor
│   ├── config.py                    # TOML + env overrides, dotted access
│   ├── models.py                    # RawDoc, Document, Entity, Metric, Chunk, Hit, Answer, RunReport
│   ├── store.py                     # SQLite schema, documents/chunks/entities/metrics/relations/runs, FTS5
│   ├── pipeline.py                  # crawl → extract → embed → store → graph → vault
│   ├── graph.py                     # co-mention + ticker edges, neighbors, bridges
│   ├── vault.py                     # Obsidian writer, manual-notes preservation, pruning
│   ├── utils.py                     # text normalization, slugs, dates, YAML/frontmatter helpers
│   ├── crawlers/
│   │   ├── base.py                  # BaseCrawler contract + throttled HTTP helpers
│   │   ├── registry.py              # builtin + plugins/ + entry-point discovery
│   │   ├── local_folder.py          # private research repositories
│   │   ├── sec_edgar.py             # 10-K/10-Q/8-K, tickers, full-text search, offline fixtures
│   │   ├── fred.py                  # FRED macro series + normalized metrics
│   │   ├── earnings_transcripts.py  # call transcripts: participants, sections, guidance
│   │   └── rss.py                   # RSS/Atom + article fetch
│   ├── parsers/                     # html (readability-lite, tables), pdf (pypdf), markdown, text
│   ├── extract/
│   │   ├── entities.py              # companies, tickers, people, themes, locations
│   │   └── metrics.py               # revenue, margins, EPS, capex, headcount… with units/periods
│   ├── rag/
│   │   ├── embeddings.py            # hashing (default), sentence-transformers, Ollama
│   │   ├── index.py                 # paragraph-aware chunking, BM25 + vector RRF
│   │   ├── llm.py                   # extractive, Ollama, OpenAI-compatible local servers
│   │   └── chat.py                  # ask(), connections, bridges, entity reports
│   └── dashboard/app.py             # Streamlit UI
├── plugins/
│   ├── README.md                    # crawler authoring guide
│   └── example_topic_crawler.py     # working template to copy
├── samples/                         # synthetic demo corpus (SEC, FRED, notes, transcripts)
├── tests/                           # extraction, pipeline, vault, RAG and crawler tests
├── data/                            # generated: brain.db, caches, vault filename map
└── vault/                           # generated Obsidian vault
```

### Generated vault layout

```
vault/
├── README.md
├── 01 Sources/
│   ├── sec-edgar/2024-11-01 Apple Inc. 10-K (2024-11-01) [cf9c7f].md
│   └── local-folder/2025-02-10 Energy thesis - capex upcycle… [d00789].md
├── 02 Entities/
│   ├── Companies/Apple Inc.md
│   ├── Tickers/AAPL.md
│   ├── Themes/Data Centers.md
│   ├── Locations/China.md
│   └── People/…
├── 03 Metrics/Revenue.md, Gross Margin.md, Capex.md, …
├── 04 Maps/
│   ├── Brain Map.md
│   ├── Companies.md
│   ├── Metrics.md
│   └── Public vs Private Bridges.md
└── .obsidian/graph.json             # colour groups for filings / notes / entities
```

Every note has a marker block:

```markdown
<!-- docbrain:auto:start -->
… regenerated on every crawl …
<!-- docbrain:auto:end -->
## Notes
Your own writing here is never touched.
```

---

## Commands

```bash
docbrain init                        # create dirs, copy example config
docbrain crawl --all                 # every enabled crawler
docbrain crawl sec_edgar -v --limit 5
docbrain crawl --list                # discovered crawlers + active params
docbrain ingest ~/papers ~/notes     # ad-hoc folders, no config edit
docbrain search "gross margin services mix" -k 8
docbrain ask "What is my thesis on utility capex?" 
docbrain ask "..." --context-only    # skip the LLM, show retrieved passages
docbrain entity "Exxon Mobil"        # documents, metrics, related entities
docbrain stats [--json]
docbrain rebuild                     # rebuild graph + rewrite the whole vault
docbrain reindex                     # re-chunk/re-embed after changing embeddings
docbrain crawlers                    # plugin status and configuration
docbrain doctor                      # dependency, DB, LLM and crawler diagnostics
docbrain serve --port 8501
```

`search` and `ask` accept `--mode hybrid|keyword|vector`. `ask --json` returns answer, citations and
connections for scripting.

---

## Configuring the corpus

### `.env` and `FRED_API_KEY`

Copy `.env.example` to `.env` in the project root. `load_config()` reads it for the CLI, the
dashboard and every crawler; nothing is ever written back.

* Real environment variables win over `.env`, so `FRED_API_KEY=… docbrain crawl fred` overrides it.
* One `KEY=value` per line; `#` starts a comment on its own line or after a space; quotes are optional.
* `.env` is gitignored. Keep credentials there, not in `config/` or a commit.

Live FRED data needs a free key from <https://fred.stlouisfed.org/docs/api/api_key.html>:

```bash
FRED_API_KEY=your-key-here
```

Then set `offline = false` under `[crawler.fred]`. An `api_key` in that block takes precedence over
the environment, and the key travels as a query parameter rather than in any URL docbrain logs.

### Private research (Markdown, PDF, text, saved HTML)

```toml
# config/crawlers.toml
[crawler.local_folder]
enabled = true
paths = ["~/research", "~/Documents/papers", "samples/web"]
extensions = [".md", ".markdown", ".txt", ".pdf", ".html", ".htm"]
exclude = ["**/.obsidian/**", "**/node_modules/**"]
default_kind = "note"
tags = ["private"]
```

Frontmatter is read and used everywhere:

```markdown
---
title: Energy thesis - capex upcycle
date: 2025-02-10
kind: note
tags: [energy, capex]
companies: [Exxon Mobil Corporation, NextEra Energy]
tickers: [XOM, NEE]
metrics:
  portfolio_capex_2025: 33000000000
---
```

Declared companies/tickers become entities immediately, so a note links to the same
`[[Exxon Mobil Corporation]]` node a 10-K does. That is what produces the
**Public vs Private Bridges** map. Inline `#tags` are picked up too.

Files are keyed by relative path and content hash: editing a note updates the same document and the
same vault note; an unchanged file is skipped on the next crawl.

### Public filings (SEC EDGAR)

EDGAR requires a descriptive `User-Agent` with contact details. Set it first:

```toml
# config/settings.toml
[http]
sec_user_agent = "Jane Doe research jane@example.com"
```

```toml
# config/crawlers.toml
[crawler.sec_edgar]
enabled = true
query = "artificial intelligence risk"     # EDGAR full-text search
forms = ["10-K", "10-Q", "8-K"]
tickers = ["AAPL", "XOM", "NVDA"]
limit = 3                                   # filings per ticker / query
start_date = "2024-01-01"                   # optional, with end_date
end_date   = "2025-12-31"
offline = false                             # true reads samples/sec instead
```

What the crawler does:

* resolves tickers through `https://www.sec.gov/files/company_tickers.json`
* reads `https://data.sec.gov/submissions/CIK##########.json` (cached 24 h)
* fetches the primary document from `https://www.sec.gov/Archives/edgar/…`
* uses `https://efts.sec.gov/LATEST/search-index` for full-text discovery
* throttles requests (`http.min_delay`, default 0.2 s) and retries with backoff
* records form type, accession number, CIK, fiscal period, 8-K item codes and detected
  `Item N.` section headings in the note's frontmatter/provenance

Respect SEC's fair-access policy: keep the rate low, set a real contact address, and do not
redistribute filings in bulk.

### Macro data (FRED)

Each FRED series becomes one document with a readable table of recent observations and normalized
metrics (`fred_gdp`, `fred_cpiaucsl`, …) carrying the right unit: dollars, percent, index or persons.

```toml
[crawler.fred]
enabled = true
series = ["GDP", "CPIAUCSL", "FEDFUNDS"]
limit = 24
```

Live data needs a free key from <https://fred.stlouisfed.org/docs/api/api_key.html>. Put it in
`.env` as `FRED_API_KEY=…` — docbrain loads `.env` from the project root automatically and never
puts the key in a URL it logs. Without a key, the crawler fails with a clear message; set
`offline = true` to read `samples/fred/<SERIES>.json` instead. Series titles also tag the note with
themes such as Inflation or Macro Rates, so FRED data joins the same graph as your notes.

### Earnings call transcripts

Transcripts are usually paywalled, so this crawler does not scrape a vendor. Point it at files you
already have, or pages you are licensed to fetch:

```toml
[crawler.earnings_transcripts]
enabled = true
paths = ["~/research/transcripts"]
urls = []
```

It detects the company, ticker, fiscal quarter, call participants and the prepared-remarks/Q&A
structure, then prepends a compact header to the indexed text. Guidance numbers in the remarks
(revenue, margin, capex) go through the same metric extractor as filings, so a call and a 10-K can
be compared directly.

### Feeds

```toml
[crawler.rss]
enabled = true
feeds = ["https://example.com/feed.xml"]
limit = 10
fetch_article = true      # download and clean the linked page, not just the summary
```

### Write your own crawler

Full guide: [`plugins/README.md`](plugins/README.md). The short version — create
`plugins/my_source.py`:

```python
from docbrain.crawlers.base import BaseCrawler
from docbrain.models import Entity, Metric, RawDoc

class MyCrawler(BaseCrawler):
    name = "my_source"
    description = "Crawl a niche source"
    defaults = {"urls": []}

    def crawl(self):
        for url in self.param("urls"):
            yield self.article(url)          # fetch + clean HTML into a RawDoc

    def enrich(self, raw: RawDoc) -> RawDoc:
        raw.metrics.append(Metric(name="utilization", value=87.4, unit="%"))
        raw.entities.append(Entity(name="Project X", type="product"))
        return raw

CRAWLER = MyCrawler
```

Enable it with a `[crawler.my_source]` block, confirm with `docbrain crawlers`, run
`docbrain crawl my_source`. The pipeline gives it entity extraction, embeddings, the graph, vault
notes and dashboard reporting for free. Broken plugins are logged and skipped, never fatal.

For non-HTML sources, parse files with `docbrain.parsers.parse_file(path)` or build `RawDoc`
yourself with an `external_id` that is stable across runs.

---

## How retrieval works

1. **Chunking** — paragraph-aware, ~1200 characters with 200 characters of overlap.
2. **Keyword index** — SQLite FTS5 with the porter tokenizer, BM25 ranking.
3. **Vectors** — normalized embeddings, cosine similarity over the local index.
4. **Fusion** — reciprocal rank fusion, which needs no score calibration between BM25 and cosine.
5. **Answer** — the top passages are numbered and given to the configured LLM, which must cite
   `[n]`. Connections for entities in the question are attached separately.

### Embedding backends (`[search] embed_backend`)

| Value | Needs | Notes |
| --- | --- | --- |
| `hashing` (default) | nothing | signed feature hashing of words + bigrams; deterministic, fast, surprisingly good with BM25 |
| `sentence-transformers` | `pip install sentence-transformers` | real semantic recall; set `embed_model` |
| `ollama` | local Ollama + `ollama pull nomic-embed-text` | uses `/api/embed` |

After changing the backend, run `docbrain reindex` (chunk vectors have different dimensions).

### Local LLMs (`[llm] backend`)

| Value | Needs | Notes |
| --- | --- | --- |
| `extractive` (default) | nothing | quotes the best evidence with citations; cannot hallucinate |
| `ollama` | `ollama serve` + `ollama pull llama3.1:8b` | best quality/setup tradeoff |
| `openai_compat` | llama.cpp server, LM Studio, vLLM… | point `base_url` at the server |

```bash
ollama pull llama3.1:8b
ollama serve
export DOCBRAIN_LLM_BACKEND=ollama     # or edit config/settings.toml
docbrain ask "Compare my energy thesis with Exxon's capex guidance"
docbrain doctor                        # confirms reachability
```

Answers always return the passages they came from, so you can verify the model.

---

## Dashboard

```bash
docbrain serve
```

* **Overview** — corpus size, sources, ingestion timeline, entity mix, graph hubs, crawler runs
* **Crawlers** — discovered plugins, active configuration, one-click run with limit/force options
* **Documents** — filter by source/kind, inspect metrics, entities, provenance and text
* **Knowledge graph** — interactive layout coloured by entity type, bridge table, connection explorer
* **Ask** — chat with citations and connection cards

The dashboard reads the same SQLite file as the CLI; it is a local tool, not a multi-user service.

---

## Knowledge graph model

Nodes are **documents**, **entities** and **metrics** (the latter two as notes). Edges:

* `document → entity` — mention with a count (`doc_entities`)
* `entity ↔ entity` — `co_mentions` when two entities occur in the same document
* `ticker → company` — `ticker_of` when a filing/note mentions both
* `entity → metric` — via metric-bearing documents

Co-mention weight grows with the number of shared documents. The top 12 entities per document are
paired, which keeps the graph meaningful instead of fully connected. In Obsidian, the same structure
appears in graph view because every entity note links to its documents and back.

Bridge detection (`04 Maps/Public vs Private Bridges.md`, dashboard, `ask`) lists entities that appear
in both public sources (`sec_edgar`, `fred`, `earnings_transcripts`) and private research — the
places where your own notes touch disclosed market data.

---

## Design decisions

* **SQLite over a vector DB.** Local, zero-ops, transactional, FTS5 built in. Vector search is a
  brute-force dot product over the index; at personal scale (tens of thousands of chunks) it is
  milliseconds and avoids a second service.
* **Rule-based extraction by default.** No model download, deterministic, auditable, and it can be
  tuned to a domain. Crawlers can add entities/metrics directly; the pipeline merges and dedupes.
* **Idempotent vault.** Filenames are allocated once and remembered (`data/vault_map.json`) so links
  stay stable when a title or date changes. Generated content is fenced by markers; user text below
  the fence survives rebuilds, and pruning skips any note you have edited.
* **Extractive fallback.** A fresh clone answers questions immediately, with citations, and never
  invents anything. Switching to Ollama is one config line.
* **Fail per document.** A bad PDF or a 403 from EDGAR increments a failure counter and the run
  continues; run reports are persisted in `runs` and shown in the dashboard.

---

## Development

```bash
pip install -r requirements-dev.txt
pytest -q            # full test suite
make test
make demo            # init + crawl the sample corpus
```

Tests cover metric/entity extraction edge cases, frontmatter ingestion, offline EDGAR parsing, FRED
unit normalization, transcript participant/section parsing, plugin discovery, incremental crawls,
vault link integrity, manual-note preservation, and grounded answers.

---

## Limitations and notes

* Extraction is heuristic: unusual phrasings, non-English documents and scanned PDFs (no OCR) will
  lose facts. Add a crawler `enrich()` hook or extend `extract/metrics.py` for your domain.
* Very long filings are truncated at `ingest.max_chars_per_doc` (400k chars) to keep notes and
  prompts usable; the truncation flag is recorded in metadata.
* The graph is co-mention based, not causal. Treat edges as "discussed together", not proof.
* ollama/llama.cpp must be running locally for generative answers; the extractive backend needs nothing.
* Streamlit is a single-user local UI. Do not expose it to the internet without adding auth.
* SEC EDGAR access is rate-limited and requires a truthful User-Agent. Cache politely, crawl slowly.
* FRED needs a free key for live data; transcripts must be files or pages you are allowed to fetch.
* The demo corpus is synthetic; it is labelled as such in the filings, transcripts and vault provenance.
