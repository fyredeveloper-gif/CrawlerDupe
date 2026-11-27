# FRED fixtures

These JSON files use the shape docbrain's FRED crawler reads in offline mode.
The values are illustrative and approximate, meant for demos and tests — they are
not an authoritative data release.

To pull real series, set `FRED_API_KEY` in `.env` (free key from
https://fred.stlouisfed.org/docs/api/api_key.html), set
`[crawler.fred] offline = false`, and list the series IDs you want.
