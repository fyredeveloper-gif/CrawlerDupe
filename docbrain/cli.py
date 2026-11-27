"""`docbrain` command line."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .config import PROJECT_ROOT, load_config
from .utils import human_int, truncate

ASCII_BANNER = r"""
  _                 _
 | |__  _ __  __ _ (_)_ __
 | '_ \| '__|/ _` || | '_ \
 | |_) | |  | (_| || | | | |
 |_.__/|_|   \__,_||_|_| |_|   local document intelligence
"""


def _print(text: str = "") -> None:
    print(text)


def _config(args: argparse.Namespace):
    return load_config(getattr(args, "config", None))


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def cmd_init(args: argparse.Namespace) -> int:
    config = _config(args)
    _print(ASCII_BANNER)
    for directory in (config.data_dir, config.cache_dir, config.vault_dir, PROJECT_ROOT / "config"):
        directory.mkdir(parents=True, exist_ok=True)

    copies = [
        ("config/settings.example.toml", "config/settings.toml"),
        ("config/crawlers.example.toml", "config/crawlers.toml"),
        (".env.example", ".env"),
    ]
    for source, target in copies:
        src, dst = PROJECT_ROOT / source, PROJECT_ROOT / target
        if src.exists() and (not dst.exists() or args.force):
            shutil.copyfile(src, dst)
            _print(f"  wrote {target}")
        elif dst.exists():
            _print(f"  kept  {target}")

    if args.force:
        _print("  note: existing data was left in place; use `docbrain rebuild` after config changes")

    _print(
        f"""
Brain:  {config.db_path}
Vault:  {config.vault_dir}
Config: {config.source or 'built-in defaults'}

Next steps:
  1. docbrain crawl --all        # ingest sample + configured sources
  2. docbrain ask "how is AI capex affecting energy demand?"
  3. docbrain serve              # dashboard at http://localhost:8501
  4. Open the vault folder in Obsidian

Add your own notes: edit `paths` under [crawler.local_folder] in config/crawlers.toml.
Add SEC coverage: set your contact email in http.sec_user_agent, then set
`offline = false` and your tickers under [crawler.sec_edgar].
"""
    )
    return 0


def cmd_crawl(args: argparse.Namespace) -> int:
    from .pipeline import Pipeline, setup_logging

    setup_logging(verbose=args.verbose, quiet=args.quiet)
    config = _config(args)
    names = args.crawlers or (["all"] if args.all or not args.crawlers else [])
    if not names:
        names = ["all"]
    with_ctx = Pipeline(config)
    try:
        if args.list:
            from .crawlers.registry import crawler_catalog

            for row in crawler_catalog(config):
                flag = "on " if row["enabled"] else "off"
                print(f"  [{flag}] {row['name']:<16} {row['description']}")
                if row["configured"]:
                    params = {k: v for k, v in row["params"].items() if k != "enabled"}
                    print(f"        {truncate(json.dumps(params, default=str), 200)}")
            return 0
        reports = with_ctx.run(
            crawler_names=names,
            limit=args.limit,
            force=args.force,
            rebuild=not args.no_graph,
            write_vault=not args.no_vault,
        )
    finally:
        with_ctx.close()

    if not reports:
        print("No crawlers ran. Check config/crawlers.toml (or run `docbrain crawl --list`).")
        return 1
    total_new = sum(r.docs_new for r in reports)
    total_failed = sum(r.docs_failed for r in reports)
    print(f"\nDone: {total_new} new document(s), {total_failed} failure(s).")
    if args.json:
        print(json.dumps([r.__dict__ for r in reports], indent=2, default=str))
    return 0 if total_failed == 0 else 2


def cmd_ingest(args: argparse.Namespace) -> int:
    from .pipeline import Pipeline, setup_logging

    setup_logging(verbose=args.verbose, quiet=args.quiet)
    pipeline = Pipeline(_config(args))
    try:
        report = pipeline.ingest_paths(args.paths, kind=args.kind, tags=args.tags)
    finally:
        pipeline.close()
    print(report.summary())
    return 0 if report.docs_failed == 0 else 2


def cmd_search(args: argparse.Namespace) -> int:
    from .rag.chat import BrainChat

    chat = BrainChat(_config(args))
    try:
        hits = chat.search(args.query, k=args.k, mode=args.mode)
    finally:
        chat.close()
    if args.json:
        print(json.dumps([h.__dict__ for h in hits], indent=2, default=str))
        return 0
    if not hits:
        print("No matches. Has anything been ingested yet? (`docbrain crawl --all`)")
        return 1
    for i, hit in enumerate(hits, 1):
        print(f"\n[{i}] {hit.title}")
        meta = " · ".join(x for x in (hit.source, hit.kind, hit.published_at) if x)
        print(f"    {meta}  (score {hit.score:.4f})")
        if hit.url:
            print(f"    {hit.url}")
        print("    " + truncate(hit.text.replace("\n", " "), 320))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from .rag.chat import BrainChat

    chat = BrainChat(_config(args))
    try:
        answer = chat.ask(args.question, k=args.k, mode=args.mode, use_llm=not args.context_only)
    finally:
        chat.close()
    if args.json:
        print(
            json.dumps(
                {
                    "question": answer.question,
                    "answer": answer.text,
                    "backend": answer.backend,
                    "elapsed_ms": answer.elapsed_ms,
                    "citations": [c.__dict__ for c in answer.citations],
                    "connections": answer.connections,
                },
                indent=2,
                default=str,
            )
        )
        return 0
    print(f"\n{answer.text}\n")
    if answer.citations:
        print("Sources")
        for i, citation in enumerate(answer.citations, 1):
            print(f"  [{i}] {citation.title} — {citation.source}"
                  f"{', ' + citation.published_at if citation.published_at else ''}")
    if answer.connections:
        print("\nConnections")
        for connection in answer.connections:
            bridge = "  ↔ public+private" if connection["bridges_public_private"] else ""
            print(f"  {connection['name']} ({connection['type']}) — "
                  f"{connection['doc_count']} doc(s) via {', '.join(connection['sources'])}{bridge}")
            for related in connection["related"][:3]:
                print(f"      ~ {related['name']} (weight {related['weight']:g})")
    print(f"\n[{answer.backend} · {answer.elapsed_ms} ms]")
    return 0


def cmd_rebuild(args: argparse.Namespace) -> int:
    from .pipeline import Pipeline, setup_logging

    setup_logging(verbose=args.verbose, quiet=args.quiet)
    pipeline = Pipeline(_config(args))
    try:
        result = pipeline.rebuild(include_vault=not args.graph_only)
    finally:
        pipeline.close()
    print("Rebuilt: " + json.dumps(result, default=str))
    return 0


def cmd_reindex(args: argparse.Namespace) -> int:
    from .pipeline import Pipeline, setup_logging

    setup_logging(verbose=args.verbose, quiet=args.quiet)
    pipeline = Pipeline(_config(args))
    try:
        result = pipeline.reindex()
    finally:
        pipeline.close()
    print("Reindexed: " + json.dumps(result))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    from .graph import graph_summary
    from .store import Store

    config = _config(args)
    store = Store(config.db_path)
    try:
        stats = store.stats()
        sources = store.source_counts()
        runs = store.recent_runs(5)
        summary = graph_summary(store)
        if args.json:
            print(json.dumps({"stats": stats, "sources": sources, "runs": runs, "graph": summary}, indent=2, default=str))
            return 0
        print(f"\nBrain: {config.db_path}")
        print(f"  documents   {stats['documents']:,}")
        print(f"  words       {human_int(stats['words'])}")
        print(f"  chunks      {stats['chunks']:,}")
        print(f"  entities    {stats['entities']:,}  {stats['by_type']}")
        print(f"  relations   {stats['relations']:,}")
        print(f"  metrics     {stats['metrics']:,}")
        print(f"  updated     {stats['last_update'] or 'never'}")
        if sources:
            print("\nSources")
            for row in sources:
                print(f"  {row['source']:<14} {row['docs']:>4} docs  {human_int(row['words']):>8} words")
        if summary["hubs"]:
            print("\nHubs")
            for hub in summary["hubs"]:
                print(f"  {hub['name']} ({hub['type']}) — {hub['docs']} doc(s)")
        if runs:
            print("\nRecent runs")
            for run in runs:
                print(f"  {run['started_at']}  {run['crawler']:<14} {run['status']:<8} "
                      f"+{run['docs_new']} ~{run['docs_updated']} ={run['docs_skipped']} !{run['docs_failed']}")
        print()
    finally:
        store.close()
    return 0


def cmd_crawlers(args: argparse.Namespace) -> int:
    from .crawlers.registry import PLUGIN_ERRORS, crawler_catalog

    config = _config(args)
    catalog = crawler_catalog(config)
    for row in catalog:
        flag = "enabled " if row["enabled"] else "disabled"
        print(f"\n{row['name']} ({flag}) — {row['description']}")
        print(f"  module: {row['module']}")
        print(f"  config: {'yes' if row['configured'] else 'no (defaults only)'}")
        if row["params"]:
            params = {k: v for k, v in row["params"].items() if k != "enabled"}
            print(f"  params: {truncate(json.dumps(params, default=str), 300)}")
        print(f"  defaults: {truncate(json.dumps(row['defaults'], default=str), 300)}")
    print(f"\nPlugin directory: {config.root / 'plugins'}")
    for error in PLUGIN_ERRORS:
        print(f"  ⚠ {error}")
    return 0


def cmd_entity(args: argparse.Namespace) -> int:
    from .rag.chat import BrainChat

    chat = BrainChat(_config(args))
    try:
        report = chat.entity_report(args.name)
    finally:
        chat.close()
    if "error" in report:
        print(report["error"])
        return 1
    entity = report["entity"]
    print(f"\n{entity['name']} ({entity['type']}) — {entity.get('doc_count', 0)} document(s)")
    print(f"  sources: {', '.join(report['sources'])}")
    if report["related"]:
        print("\nRelated")
        for related in report["related"][:12]:
            print(f"  {related['name']} ({related['type']}) — {related['kind']} weight {related['weight']:g}")
    if report["documents"]:
        print("\nDocuments")
        for doc in report["documents"][:20]:
            print(f"  {doc.get('published_at') or '          '}  [{doc['source']}] {doc['title']}")
    if report["metrics"]:
        print("\nMetrics")
        for metric in report["metrics"][:15]:
            print(f"  {metric['name']:<20} {metric['value']:>16,.2f} {metric['unit']:<10} {metric['period']}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import subprocess

    app = Path(__file__).parent / "dashboard" / "app.py"
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("Streamlit is not installed. Run: pip install -r requirements.txt")
        return 1
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.port", str(args.port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    print(f"Dashboard: http://localhost:{args.port}")
    return subprocess.call(cmd)


def cmd_doctor(args: argparse.Namespace) -> int:
    import importlib

    config = _config(args)
    ok = True
    print(f"\ndocbrain {__version__}  (python {sys.version.split()[0]})")
    print(f"  root:   {config.root}")
    print(f"  config: {config.source or 'built-in defaults'}")
    print(f"  db:     {config.db_path} {'✓' if config.db_path.exists() else '(not created yet)'}")
    print(f"  vault:  {config.vault_dir} {'✓' if config.vault_dir.exists() else '(not created yet)'}")

    print("\nDependencies")
    for module, hint in [
        ("httpx", "HTTP crawlers"), ("bs4", "HTML parsing"), ("pypdf", "PDF parsing"),
        ("streamlit", "dashboard"), ("plotly", "dashboard charts"), ("networkx", "graph layout"),
    ]:
        try:
            importlib.import_module(module)
            print(f"  ✓ {module:<12} {hint}")
        except ImportError:
            optional = module in {"streamlit", "plotly", "networkx", "pypdf"}
            print(f"  {'○' if optional else '✗'} {module:<12} missing (pip install {module})")
            ok = ok and optional

    print("\nRetrieval / LLM")
    try:
        from .rag.embeddings import get_embedder
        from .rag.llm import llm_status

        search_cfg = config.get("search", {})
        embedder = get_embedder(
            backend=search_cfg.get("embed_backend", "hashing"),
            model=search_cfg.get("embed_model", ""),
            dim=int(search_cfg.get("embed_dim", 512)),
        )
        vector = embedder.embed_query("dimension probe")
        print(f"  embedder: {embedder.name} ({len(vector)} dims)")
        status = llm_status(config)
        mark = "✓" if status["reachable"] else "○"
        print(f"  {mark} llm:     {status['backend']} {status.get('model', '')} — {status['detail']}")
        if not status["reachable"]:
            print("            extractive answers still work; start Ollama for synthesis")
    except Exception as exc:
        print(f"  ✗ retrieval: {exc}")
        ok = False

    print("\nCrawlers")
    from .crawlers.registry import crawler_catalog

    for row in crawler_catalog(config):
        print(f"  {'✓' if row['enabled'] else '○'} {row['name']:<16} {row['description']}")
    sec_agent = str(config.get("http", {}).get("sec_user_agent") or "")
    print(f"  {'✓' if sec_agent else '○'} SEC user agent: {sec_agent or 'not set (set http.sec_user_agent)'}")
    print()
    return 0 if ok else 1


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docbrain",
        description="Local-first document intelligence and knowledge graph.",
    )
    parser.add_argument("--version", action="version", version=f"docbrain {__version__}")
    parser.add_argument("--config", help="path to settings.toml", default=None)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    parser.add_argument("-q", "--quiet", action="store_true", help="errors only")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="create config, data and vault folders")
    p_init.add_argument("--force", action="store_true", help="overwrite example config files")
    p_init.set_defaults(func=cmd_init)

    p_crawl = sub.add_parser("crawl", help="run crawlers")
    p_crawl.add_argument("crawlers", nargs="*", help="crawler names (default: all enabled)")
    p_crawl.add_argument("--all", action="store_true", help="run every enabled crawler")
    p_crawl.add_argument("--limit", type=int, default=None, help="max documents per crawler")
    p_crawl.add_argument("--force", action="store_true", help="re-process unchanged documents")
    p_crawl.add_argument("--no-vault", action="store_true", help="skip Obsidian note writing")
    p_crawl.add_argument("--no-graph", action="store_true", help="skip relation rebuild")
    p_crawl.add_argument("--list", action="store_true", help="list available crawlers")
    p_crawl.add_argument("--json", action="store_true", help="print run reports as JSON")
    p_crawl.set_defaults(func=cmd_crawl)

    p_ingest = sub.add_parser("ingest", help="ingest ad-hoc files or folders")
    p_ingest.add_argument("paths", nargs="+")
    p_ingest.add_argument("--kind", default="note")
    p_ingest.add_argument("--tags", nargs="*", default=["private", "adhoc"])
    p_ingest.set_defaults(func=cmd_ingest)

    p_search = sub.add_parser("search", help="hybrid search across the brain")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=8)
    p_search.add_argument("--mode", choices=["hybrid", "keyword", "vector"], default="hybrid")
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="ask a question, with citations and connections")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=8)
    p_ask.add_argument("--mode", choices=["hybrid", "keyword", "vector"], default="hybrid")
    p_ask.add_argument("--context-only", action="store_true", help="skip the LLM, show retrieved passages")
    p_ask.add_argument("--json", action="store_true")
    p_ask.set_defaults(func=cmd_ask)

    p_rebuild = sub.add_parser("rebuild", help="rebuild relations and/or the whole vault")
    p_rebuild.add_argument("--graph-only", action="store_true")
    p_rebuild.set_defaults(func=cmd_rebuild)

    p_reindex = sub.add_parser("reindex", help="re-chunk and re-embed all documents")
    p_reindex.set_defaults(func=cmd_reindex)

    p_stats = sub.add_parser("stats", help="brain statistics")
    p_stats.add_argument("--json", action="store_true")
    p_stats.set_defaults(func=cmd_stats)

    p_crawlers = sub.add_parser("crawlers", help="list crawlers and plugin status")
    p_crawlers.set_defaults(func=cmd_crawlers)

    p_entity = sub.add_parser("entity", help="show everything known about an entity")
    p_entity.add_argument("name")
    p_entity.set_defaults(func=cmd_entity)

    p_serve = sub.add_parser("serve", help="start the Streamlit dashboard")
    p_serve.add_argument("--port", type=int, default=8501)
    p_serve.set_defaults(func=cmd_serve)

    p_doctor = sub.add_parser("doctor", help="check environment and configuration")
    p_doctor.set_defaults(func=cmd_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except KeyError as exc:
        print(f"Error: {exc.args[0] if exc.args else exc}")
        return 1
    except Exception as exc:  # keep the CLI readable; -v shows the traceback
        if getattr(args, "verbose", False):
            raise
        print(f"Error: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
