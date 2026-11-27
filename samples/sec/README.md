# SEC fixtures (synthetic)

These files are **written for the demo**, in the shape of SEC filings. They are
not actual EDGAR documents and must not be cited as such. They exist so that
`docbrain crawl --all` works offline: the SEC crawler's `offline = true` mode
reads the filenames as `TICKER_FORM_DATE.htm` and parses them like real filings.

To use real EDGAR data, set `http.sec_user_agent` to a real contact address in
`config/settings.toml`, set `[crawler.sec_edgar] offline = false`, and list the
tickers or full-text query you care about.
