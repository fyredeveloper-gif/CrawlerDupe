# Crawler plugins

Drop a `.py` file in this folder and docbrain discovers it on the next run. No
registration, no packaging, no restart of the brain process.

## The contract

```python
class MyCrawler(BaseCrawler):
    name = "my_source"                 # unique; matches [crawler.my_source] in config
    description = "One line shown in the dashboard"
    defaults = {"urls": []}            # config.toml values override these

    def crawl(self) -> Iterator[RawDoc]:
        for url in self.param("urls"):
            yield self.article(url)    # fetch + clean HTML, or build RawDoc yourself

    def enrich(self, raw: RawDoc) -> RawDoc:
        raw.metrics.append(Metric(name="utilization", value=87.4, unit="%"))
        raw.entities.append(Entity(name="Project X", type="product"))
        return raw

CRAWLER = MyCrawler
```

`crawl()` is the only required method. Yield `RawDoc` objects:

| field | purpose |
| --- | --- |
| `source` | crawler name (use `self.name`) |
| `external_id` | stable identity; re-ingesting the same id updates the document |
| `title`, `text` | display title and clean plain text |
| `url`, `path` | provenance, written into the vault note |
| `published_at` | ISO date when known (drives sorting and metric periods) |
| `kind` | `article`, `note`, `paper`, `sec_10k`, ... |
| `metadata` | arbitrary JSON stored with the document |
| `tags`, `entities`, `metrics` | optional pre-extracted facts |

## Useful helpers from `BaseCrawler`

* `self.fetch(url)` - throttled GET with retries and backoff
* `self.get_json(url)` - same, parsed
* `self.article(url)` - fetch + HTML cleaning into a `RawDoc`
* `self.param("key", default)` - resolved config value
* `self.log` - logger; warnings are surfaced in the dashboard

Parse local files with `docbrain.parsers.parse_file(path)` and build `RawDoc`s
yourself if the source is not HTML.

## Enable and run

```toml
# config/crawlers.toml
[crawler.my_source]
enabled = true
urls = ["https://example.com/research"]
```

```bash
docbrain crawlers             # confirm it was discovered
docbrain crawl my_source -v   # run just this one
```

The pipeline then handles extraction, embedding, storage, graph edges and the
Obsidian notes - identical treatment to the built-in crawlers.

See `example_topic_crawler.py` for a complete, working template.
