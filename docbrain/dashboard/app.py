"""docbrain dashboard - run with `docbrain serve` or `streamlit run docbrain/dashboard/app.py`."""

from __future__ import annotations

import math
import sys
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docbrain.config import load_config
from docbrain.graph import graph_summary
from docbrain.rag.chat import BrainChat
from docbrain.rag.llm import llm_status
from docbrain.store import Store

st.set_page_config(page_title="docbrain", page_icon="🧠", layout="wide")

TYPE_COLORS = {
    "company": "#4C9AFF",
    "ticker": "#00B8D9",
    "person": "#FFAB00",
    "theme": "#9F7AEA",
    "location": "#36B37E",
    "product": "#FF7452",
    "other": "#8C9BAB",
}
CSS = """
<style>
  .block-container {padding-top: 2rem; max-width: 1300px;}
  div[data-testid="stMetric"] {background: rgba(128,128,128,0.08); padding: 14px 18px; border-radius: 10px;}
  .st-key-brain_loom {border-radius: 16px; overflow: hidden; border: 1px solid rgba(125,249,255,0.16);
                      box-shadow: 0 18px 45px rgba(0,0,0,0.28);}
  @keyframes loomPulse {0%, 100% {opacity: .55;} 50% {opacity: 1;}}
  .st-key-brain_loom .js-plotly-plot .scatterlayer .trace:first-child {
    animation: loomPulse 4.5s ease-in-out infinite;
  }
  @media (prefers-reduced-motion: reduce) {
    .st-key-brain_loom .js-plotly-plot .scatterlayer .trace:first-child {animation: none;}
  }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_store(db_path: str) -> Store:
    return Store(db_path)


@st.cache_resource(show_spinner=False)
def get_chat(db_path: str) -> BrainChat:
    # Reuse the exact store the dashboard reads, so both never point at different databases.
    config = load_config()
    return BrainChat(config, store=get_store(db_path))


CRAWLER_COLORS = {
    "local_folder": "#7DF9FF",
    "sec_edgar": "#FFB86C",
    "fred": "#BD93F9",
    "earnings_transcripts": "#50FA7B",
    "rss": "#FF79C6",
    "example_topic": "#8BE9FD",
}
LOOM_BG = "#070b14"


def _crawler_targets(params: dict) -> list[str]:
    """Human-readable targets from a crawler's config, e.g. tickers and FRED series."""
    labels = {
        "tickers": "tickers", "series": "series", "paths": "paths",
        "feeds": "feeds", "start_urls": "start URLs", "urls": "URLs", "query": "query",
    }
    out: list[str] = []
    for key, label in labels.items():
        value = params.get(key)
        if not value:
            continue
        if isinstance(value, str):
            value = [value]
        out.append(f"{label}: " + ", ".join(str(v) for v in list(value)[:5]))
    return out


def _entities_by_source(store: Store, per_source: int = 6) -> dict[str, list[str]]:
    rows = store.query(
        """SELECT d.source AS source, e.name AS name, COUNT(*) AS mentions
           FROM doc_entities de
           JOIN documents d ON d.doc_id = de.doc_id
           JOIN entities e ON e.entity_id = de.entity_id
           GROUP BY d.source, e.entity_id
           ORDER BY mentions DESC, e.doc_count DESC"""
    )
    grouped: dict[str, list[str]] = {}
    for row in rows:
        names = grouped.setdefault(row["source"], [])
        if len(names) < per_source:
            names.append(row["name"])
    return grouped


def _latest_runs(store: Store, limit: int = 100) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for run in store.recent_runs(limit):
        latest.setdefault(run["crawler"], run)
    return latest


def _loom_dossier(strand: dict) -> str:
    """The hover card: what this crawler is gathering and what it has gathered."""
    status = "● active" if strand["enabled"] else "● inactive (disabled in crawlers.toml)"
    targets = " · ".join(strand["targets"]) or "crawler defaults"
    entities = ", ".join(strand["entities"][:5]) or "none yet"
    latest = " · ".join(
        f"{escape(doc['title'][:44])} ({escape(doc['published_at'] or 'n/d')})"
        for doc in strand["latest"][:2]
    ) or "none yet"
    run = strand.get("last_run") or {}
    last = (
        f"{escape(str(run.get('started_at', '')).replace('T', ' ').rstrip('Z'))} · {escape(str(run.get('status', 'unknown')))}"
        if run else "no runs recorded"
    )
    return "<br>".join(
        [
            f"<b>{escape(strand['name'])}</b>   {status}",
            escape(strand["description"] or ""),
            f"<b>Targets</b>  {escape(targets)}",
            f"<b>Gathered</b>  {strand['docs']:,} documents · {strand['words']:,} words",
            f"<b>Entities</b>  {escape(entities)}",
            f"<b>Latest</b>  {latest}",
            f"<b>Last run</b>  {last}",
        ]
    )


def _bezier(p0, p1, p2, p3, steps: int = 48) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        m = 1 - t
        x = m**3 * p0[0] + 3 * m**2 * t * p1[0] + 3 * m * t**2 * p2[0] + t**3 * p3[0]
        y = m**3 * p0[1] + 3 * m**2 * t * p1[1] + 3 * m * t**2 * p2[1] + t**3 * p3[1]
        points.append((x, y))
    return points


def _loom_figure(strands: list[dict]):
    """Crawlers as glowing threads entering a central loom; each exits as gathered documents."""
    import plotly.graph_objects as go

    figure = go.Figure()
    # First trace so the CSS pulse targets the core halo.
    figure.add_trace(
        go.Scatter(
            x=[0, 0, 0], y=[0, 0, 0], mode="markers", hoverinfo="skip", showlegend=False,
            marker=dict(size=[340, 210, 110],
                        color=["rgba(56,189,248,0.05)", "rgba(99,179,237,0.07)", "rgba(165,243,252,0.10)"],
                        line=dict(width=0)),
        )
    )
    angles = [2 * math.pi * i / 72 for i in range(73)]
    figure.add_trace(
        go.Scatter(x=[0.44 * math.cos(a) for a in angles], y=[0.44 * math.sin(a) for a in angles],
                   mode="lines", line=dict(color="rgba(125,249,255,0.20)", width=1, dash="dot"),
                   hoverinfo="skip", showlegend=False)
    )
    # The loom beam.
    figure.add_trace(
        go.Scatter(x=[0, 0], y=[-0.96, 0.96], mode="lines",
                   line=dict(color="rgba(56,189,248,0.10)", width=24), hoverinfo="skip", showlegend=False)
    )
    figure.add_trace(
        go.Scatter(x=[0, 0], y=[-0.96, 0.96], mode="lines",
                   line=dict(color="rgba(186,230,253,0.85)", width=2), hoverinfo="skip", showlegend=False)
    )
    # Loom filaments.
    fx: list[float | None] = []
    fy: list[float | None] = []
    for y in (-0.72, -0.48, -0.24, 0.0, 0.24, 0.48, 0.72):
        fx += [-0.26, 0.26, None]
        fy += [y, y, None]
    figure.add_trace(
        go.Scatter(x=fx, y=fy, mode="lines", line=dict(color="rgba(125,249,255,0.16)", width=1),
                   hoverinfo="skip", showlegend=False)
    )

    count = max(len(strands), 1)
    for i, strand in enumerate(strands):
        y0 = 0.80 - 1.60 * i / max(count - 1, 1)
        y_cross = y0 * 0.45
        y_out = y0 * 0.82
        left = _bezier((-1.16, y0), (-0.62, y0), (-0.20, y_cross), (0.0, y_cross))
        right = _bezier((0.0, y_cross), (0.20, y_cross), (0.62, y_out), (1.16, y_out))
        xs = [p[0] for p in left] + [p[0] for p in right]
        ys = [p[1] for p in left] + [p[1] for p in right]
        color = CRAWLER_COLORS.get(strand["name"], "#8C9BAB")
        enabled = strand["enabled"]
        width = 1.4 if not enabled else 2.2 + min(strand["docs"], 12) * 0.28
        dossier = _loom_dossier(strand)

        # Wide soft glow underneath the thread.
        figure.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                       opacity=0.12 if enabled else 0.05,
                       line=dict(color=color, width=width + 9))
        )
        # Transparent wide hit area so the dossier is easy to hover.
        figure.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", hovertext=dossier, hoverinfo="text",
                       showlegend=False, line=dict(color="rgba(255,255,255,0.001)", width=18))
        )
        figure.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                       opacity=1.0 if enabled else 0.35,
                       line=dict(color=color, width=width,
                                 dash="solid" if enabled else "dot"))
        )
        # Crossing node on the beam.
        figure.add_trace(
            go.Scatter(x=[0], y=[y_cross], mode="markers", hoverinfo="skip", showlegend=False,
                       opacity=1.0 if enabled else 0.35,
                       marker=dict(size=7, color=color, line=dict(width=1.5, color="#e6f7ff")))
        )
        # Document orb at the far end, sized by volume.
        figure.add_trace(
            go.Scatter(x=[1.16], y=[y_out], mode="markers", hovertext=dossier, hoverinfo="text",
                       showlegend=False, opacity=1.0 if enabled else 0.35,
                       marker=dict(size=9 + min(strand["docs"], 14) * 0.9, color=color,
                                   line=dict(width=1.5, color="rgba(230,247,255,0.75)")))
        )
        figure.add_annotation(
            x=-1.16, y=y0 + 0.055, text=f"<b>{escape(strand['name'])}</b>", showarrow=False,
            xanchor="left", yanchor="bottom",
            font=dict(size=10.5, color=color if enabled else "rgba(140,155,171,0.55)"),
        )
        figure.add_annotation(
            x=1.23, y=y_out, text=f"{strand['docs']} docs", showarrow=False, xanchor="left",
            font=dict(size=10, color="rgba(200,220,240,0.65)" if enabled else "rgba(140,155,171,0.45)"),
        )

    figure.add_annotation(x=-1.16, y=-1.0, text="CRAWLERS", showarrow=False, xanchor="left",
                          font=dict(size=9, color="rgba(140,180,220,0.55)"))
    figure.add_annotation(x=1.16, y=-1.0, text="GATHERED", showarrow=False, xanchor="right",
                          font=dict(size=9, color="rgba(140,180,220,0.55)"))
    figure.add_annotation(x=0, y=1.0, text="B R A I N", showarrow=False,
                          font=dict(size=9, color="rgba(186,230,253,0.55)"))
    figure.update_layout(
        height=560, margin=dict(l=8, r=8, t=18, b=8),
        paper_bgcolor=LOOM_BG, plot_bgcolor=LOOM_BG,
        xaxis=dict(visible=False, range=[-1.30, 1.44], fixedrange=True),
        yaxis=dict(visible=False, range=[-1.08, 1.08], fixedrange=True),
        hovermode="closest", showlegend=False,
        hoverlabel=dict(bgcolor="#0c1422", bordercolor="#28405f",
                        font=dict(color="#dce9f7", size=11), align="left"),
        font=dict(family="Inter, system-ui, sans-serif"),
    )
    return figure


config = load_config()
config.ensure_dirs()
store = get_store(str(config.db_path))

# --------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("🧠 docbrain")
    stats = store.stats()
    st.caption(f"{stats['documents']:,} documents · {stats['entities']:,} entities")
    st.caption(f"`{config.db_path}`")
    status = llm_status(config)
    mark = "🟢" if status["reachable"] else "🟡"
    st.caption(f"{mark} LLM: **{status['backend']}** {status.get('model', '')}")
    if not status["reachable"]:
        st.caption("Extractive answers active. Start Ollama for synthesis.")
    st.divider()
    st.caption("Refresh after ingesting:")
    if st.button("↻ Reload data", width="stretch"):
        # Streamlit keeps cache_resource objects for the whole process, so close the SQLite
        # handle before dropping it; otherwise every reload leaks a connection.
        get_store(str(config.db_path)).close()
        get_chat.clear()
        get_store.clear()
        st.rerun()
    st.divider()
    st.caption(
        "Vault: `" + str(config.vault_dir) + "`\n\n"
        "Open that folder in Obsidian to browse the generated graph."
    )

overview_tab, brain_tab, crawlers_tab, docs_tab, graph_tab, ask_tab = st.tabs(
    ["Overview", "BRAIN", "Crawlers", "Documents", "Knowledge graph", "Ask"]
)

# --------------------------------------------------------------------------
# overview
# --------------------------------------------------------------------------
with overview_tab:
    st.subheader("Brain status")
    cols = st.columns(5)
    cols[0].metric("Documents", f"{stats['documents']:,}")
    cols[1].metric("Words indexed", f"{stats['words'] / 1e6:,.2f}M" if stats["words"] > 1e6 else f"{stats['words']:,}")
    cols[2].metric("Entities", f"{stats['entities']:,}")
    cols[3].metric("Graph edges", f"{stats['relations']:,}")
    cols[4].metric("Metrics", f"{stats['metrics']:,}")

    if stats["documents"] == 0:
        st.info(
            "The brain is empty. Run `docbrain crawl --all` in the terminal, or use the "
            "**Crawlers** tab to ingest the sample corpus."
        )

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Documents by source")
        sources = pd.DataFrame(store.source_counts())
        if not sources.empty:
            sources["words"] = sources["words"].fillna(0).astype(int)
            st.dataframe(
                sources.rename(columns={"docs": "documents", "updated": "last update"}),
                width="stretch", hide_index=True,
            )
        else:
            st.caption("No sources yet.")

        st.markdown("#### Ingestion timeline")
        timeline = pd.DataFrame(store.ingestion_timeline(90))
        if not timeline.empty:
            timeline = timeline.sort_values("day")
            st.bar_chart(timeline.set_index("day")["docs"], height=220)
        else:
            st.caption("No documents ingested yet.")
    with right:
        st.markdown("#### Entity mix")
        by_type = stats.get("by_type") or {}
        if by_type:
            frame = pd.DataFrame({"type": list(by_type), "count": list(by_type.values())})
            try:
                import plotly.express as px

                fig = px.pie(frame, names="type", values="count", hole=0.55,
                             color="type", color_discrete_map=TYPE_COLORS)
                fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=260,
                                  showlegend=True, legend=dict(orientation="h"))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            except ImportError:
                st.bar_chart(frame.set_index("type")["count"])
        else:
            st.caption("Entities appear after the first crawl.")

        st.markdown("#### Graph hubs")
        summary = graph_summary(store)
        if summary["hubs"]:
            st.dataframe(pd.DataFrame(summary["hubs"]), width="stretch", hide_index=True)
        else:
            st.caption("Run a crawl to build the graph.")

    st.markdown("#### Recent crawler runs")
    runs = pd.DataFrame(store.recent_runs(15))
    if not runs.empty:
        runs = runs[["started_at", "crawler", "status", "docs_new", "docs_updated",
                     "docs_skipped", "docs_failed", "message"]]
        runs.columns = ["started", "crawler", "status", "new", "updated", "unchanged", "failed", "message"]
        st.dataframe(runs, width="stretch", hide_index=True)
    else:
        st.caption("No runs recorded yet.")

# --------------------------------------------------------------------------
# brain (crawler loom)
# --------------------------------------------------------------------------
with brain_tab:
    from docbrain.crawlers.registry import crawler_catalog

    st.subheader("BRAIN")
    st.caption(
        "Every crawler is a strand running through the loom: it enters from the left, "
        "weaves through the core, and exits as the documents it gathered. Lit strands are "
        "enabled; hover any strand for that crawler's dossier."
    )
    catalog = crawler_catalog(config)
    source_rows = {row["source"]: row for row in store.source_counts()}
    entities_by_source = _entities_by_source(store)
    latest_runs = _latest_runs(store)

    strands = []
    for row in catalog:
        source_row = source_rows.get(row["name"], {})
        strands.append(
            {
                "name": row["name"],
                "description": row["description"],
                "enabled": bool(row["enabled"]),
                "targets": _crawler_targets(row["params"]),
                "docs": int(source_row.get("docs") or 0),
                "words": int(source_row.get("words") or 0),
                "entities": entities_by_source.get(row["name"], []),
                "latest": store.documents(limit=3, source=row["name"]),
                "last_run": latest_runs.get(row["name"]),
            }
        )
    # Active crawlers claim the inner lanes; inactive ones settle to the bottom.
    strands.sort(key=lambda s: (not s["enabled"], -s["docs"], s["name"]))

    if strands:
        with st.container(key="brain_loom"):
            st.plotly_chart(
                _loom_figure(strands), width="stretch",
                config={"displayModeBar": False, "scrollZoom": False},
            )
        active = sum(1 for s in strands if s["enabled"])
        gathered = sum(s["docs"] for s in strands)
        words = sum(s["words"] for s in strands)
        st.caption(
            f"{active} of {len(strands)} crawlers active · {gathered:,} documents · "
            f"{words:,} words gathered · strand width and orb size scale with volume"
        )
    else:
        st.info("No crawlers discovered. Add one under `plugins/` or enable a built-in in `config/crawlers.toml`.")

# --------------------------------------------------------------------------
# crawlers
# --------------------------------------------------------------------------
with crawlers_tab:
    from docbrain.crawlers.registry import PLUGIN_ERRORS, crawler_catalog
    from docbrain.pipeline import Pipeline

    st.subheader("Crawler plugins")
    st.caption(
        "Built-ins plus every `.py` in `plugins/`. Configure instances in `config/crawlers.toml`, "
        "or drop a new crawler class into `plugins/` - it appears here on reload."
    )
    catalog = crawler_catalog(config)
    frame = pd.DataFrame(
        [
            {
                "crawler": row["name"],
                "enabled": "yes" if row["enabled"] else "no",
                "description": row["description"],
                "configured": "yes" if row["configured"] else "defaults",
                "module": row["module"],
            }
            for row in catalog
        ]
    )
    st.dataframe(frame, width="stretch", hide_index=True)
    for error in PLUGIN_ERRORS:
        st.warning(error)

    last_run = st.session_state.pop("last_run", None)
    if last_run:
        summary = (
            f"{last_run['crawler']}: {last_run['docs_new']} new, {last_run['docs_updated']} updated, "
            f"{last_run['docs_skipped']} unchanged, {last_run['docs_failed']} failed"
        )
        if last_run.get("status") == "error":
            st.error(summary)
        else:
            st.success(summary)
        if last_run.get("message"):
            st.warning(last_run["message"])

    st.divider()
    st.subheader("Run a crawler")
    names = [row["name"] for row in catalog]
    if names:
        with st.form("run_crawler"):
            name = st.selectbox("Crawler", names)
            selected = next(row for row in catalog if row["name"] == name)
            if selected["params"]:
                with st.expander("Active parameters"):
                    st.json({k: v for k, v in selected["params"].items() if k != "enabled"})
            limit = st.number_input("Max documents this run", min_value=1, max_value=1000, value=10)
            col_a, col_b = st.columns(2)
            force = col_a.checkbox("Re-process unchanged", value=False)
            write_vault = col_b.checkbox("Write Obsidian notes", value=True)
            submitted = st.form_submit_button("▶ Run", type="primary")

        if submitted:
            pipeline = Pipeline(config, store=store)
            try:
                with st.spinner(f"Running {name}…"):
                    reports = pipeline.run([name], limit=int(limit), force=force, write_vault=write_vault)
            finally:
                pipeline.close()
            if reports:
                st.session_state["last_run"] = reports[0].__dict__
                st.rerun()
            else:
                st.warning("Crawler was not selected or is disabled in config/crawlers.toml.")
    else:
        st.warning("No crawlers discovered.")

# --------------------------------------------------------------------------
# documents
# --------------------------------------------------------------------------
with docs_tab:
    st.subheader("Documents")
    sources = ["All"] + [row["source"] for row in store.source_counts()]
    kinds = ["All"] + [row["kind"] for row in store.doc_type_counts()]
    col_a, col_b, col_c = st.columns([2, 2, 3])
    source_filter = col_a.selectbox("Source", sources)
    kind_filter = col_b.selectbox("Kind", kinds)
    text_filter = col_c.text_input("Title contains", "")

    docs = store.documents(
        limit=200,
        source=None if source_filter == "All" else source_filter,
        kind=None if kind_filter == "All" else kind_filter,
        search=text_filter or None,
    )
    if not docs:
        st.info("No documents match. Ingest something first.")
    else:
        table = pd.DataFrame(
            [
                {
                    "title": doc["title"],
                    "source": doc["source"],
                    "kind": doc["kind"],
                    "published": doc["published_at"] or "",
                    "words": doc["word_count"],
                    "doc_id": doc["doc_id"],
                }
                for doc in docs
            ]
        )
        st.dataframe(table.drop(columns=["doc_id"]), width="stretch", hide_index=True, height=280)
        labels = {f"{doc['title']}  ·  {doc['source']}  ·  {doc['doc_id'][:6]}": doc["doc_id"] for doc in docs}
        choice = st.selectbox("Inspect document", list(labels))
        doc = store.get_document(labels[choice])
        if doc:
            meta_cols = st.columns(4)
            meta_cols[0].metric("Words", f"{doc['word_count']:,}")
            meta_cols[1].metric("Entities", len(store.document_entities(doc["doc_id"])))
            meta_cols[2].metric("Metrics", len(store.document_metrics(doc["doc_id"])))
            meta_cols[3].metric("Kind", doc["kind"])
            info = {k: doc.get(k) for k in ("source", "published_at", "url", "path", "ingested_at") if doc.get(k)}
            st.json(info, expanded=False)

            metrics = store.document_metrics(doc["doc_id"])
            if metrics:
                st.markdown("**Extracted metrics**")
                st.dataframe(
                    pd.DataFrame(metrics)[["name", "value", "unit", "period"]],
                    width="stretch", hide_index=True,
                )

            entities = store.document_entities(doc["doc_id"])
            if entities:
                st.markdown("**Entities**")
                st.write(" · ".join(f"{e['name']} ({e['type']})" for e in entities[:20]))

            with st.expander("Document text", expanded=False):
                st.text(doc["text"][:8000])

            st.caption(f"Vault note: {config.vault_dir} / {doc['source']} / {doc['title']}")

# --------------------------------------------------------------------------
# knowledge graph
# --------------------------------------------------------------------------
with graph_tab:
    st.subheader("Knowledge graph")
    st.caption(
        "Edges are entity co-mentions and ticker↔company links derived from the documents. "
        "Blue nodes are public sources, green are private research; bridges matter most."
    )
    controls = st.columns([2, 2, 2])
    entity_limit = controls[0].slider("Entities shown", 10, 120, 40, step=5)
    min_weight = controls[1].slider("Minimum edge weight", 1.0, 12.0, 1.0, step=0.5)
    types = controls[2].multiselect(
        "Entity types", ["company", "ticker", "theme", "person", "location", "product", "other"],
        default=["company", "ticker", "theme"],
    )

    subgraph = store.subgraph(entity_limit=entity_limit, min_weight=min_weight)
    nodes = [n for n in subgraph["nodes"] if n["type"] in types] if types else subgraph["nodes"]
    node_ids = {n["id"] for n in nodes}
    edges = [e for e in subgraph["edges"] if e["source"] in node_ids and e["target"] in node_ids]

    if not nodes:
        st.info("No graph yet. Ingest documents, then reload.")
    else:
        try:
            import networkx as nx
            import plotly.graph_objects as go

            graph = nx.Graph()
            for node in nodes:
                graph.add_node(node["id"])
            for edge in edges:
                graph.add_edge(edge["source"], edge["target"], weight=edge["weight"])
            positions = nx.spring_layout(graph, seed=42, k=1.1 / max(len(nodes), 2) ** 0.3, iterations=80)

            edge_x, edge_y = [], []
            for edge in edges:
                x0, y0 = positions[edge["source"]]
                x1, y1 = positions[edge["target"]]
                edge_x += [x0, x1, None]
                edge_y += [y0, y1, None]
            edge_trace = go.Scatter(
                x=edge_x, y=edge_y, mode="lines",
                line=dict(width=0.7, color="rgba(140,155,171,0.45)"),
                hoverinfo="none", showlegend=False,
            )

            traces = [edge_trace]
            for entity_type in sorted({n["type"] for n in nodes}):
                group = [n for n in nodes if n["type"] == entity_type]
                traces.append(
                    go.Scatter(
                        x=[positions[n["id"]][0] for n in group],
                        y=[positions[n["id"]][1] for n in group],
                        mode="markers+text",
                        text=[n["name"] for n in group],
                        textposition="top center",
                        textfont=dict(size=9),
                        marker=dict(
                            size=[8 + min(n["docs"], 30) * 1.2 for n in group],
                            color=TYPE_COLORS.get(entity_type, "#8C9BAB"),
                            line=dict(width=1, color="rgba(255,255,255,0.6)"),
                        ),
                        name=entity_type,
                        hovertext=[f"{n['name']} · {n['type']} · {n['docs']} doc(s)" for n in group],
                        hoverinfo="text",
                    )
                )
            figure = go.Figure(data=traces)
            figure.update_layout(
                height=560, margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(visible=False), yaxis=dict(visible=False),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.0),
                dragmode="pan",
            )
            st.plotly_chart(figure, width="stretch")
        except ImportError:
            st.warning("Install `networkx` and `plotly` for the interactive graph.")
            st.dataframe(pd.DataFrame(nodes), width="stretch", hide_index=True)

        st.markdown("#### Public ↔ private bridges")
        chat = get_chat(str(config.db_path))
        bridges = chat.bridges(limit=25)
        if bridges:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"entity": b["name"], "type": b["type"], "documents": b["doc_count"],
                         "sources": ", ".join(b["sources"])}
                        for b in bridges
                    ]
                ),
                width="stretch", hide_index=True,
            )
            st.caption("These entities appear in both public sources (SEC, FRED, transcripts) and your own research.")
        else:
            st.caption("No cross-source entities yet. Ingest both a filing and a note mentioning the same company.")

        st.markdown("#### Explore a connection")
        col_a, col_b = st.columns(2)
        left = col_a.text_input("Entity A", placeholder="Apple")
        right = col_b.text_input("Entity B", placeholder="NVIDIA")
        if left and right:
            result = chat.explain_connection(left, right)
            if "error" in result:
                st.warning(result["error"])
            else:
                st.write(f"**{result['left']['name']}** ↔ **{result['right']['name']}**")
                if result["related"]:
                    st.success(f"Direct edge, weight {result['related'][0]['weight']:g}")
                else:
                    st.info("No direct edge. Shared documents below.")
                if result["shared_documents"]:
                    st.dataframe(pd.DataFrame(result["shared_documents"]), width="stretch", hide_index=True)
                else:
                    st.caption("No shared documents.")

# --------------------------------------------------------------------------
# ask
# --------------------------------------------------------------------------
with ask_tab:
    st.subheader("Ask your brain")
    st.caption(
        "Hybrid retrieval (BM25 + embeddings) over filings and notes. Answers cite passages; "
        "connections show which entities bridge public data and private research."
    )
    chat = get_chat(str(config.db_path))
    controls = st.columns([1, 3])
    k = controls[0].slider("Passages", 3, 12, 6)
    mode = controls[1].radio("Retrieval", ["hybrid", "keyword", "vector"], horizontal=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for citation in message.get("citations", []):
                with st.expander(f"[{citation['index']}] {citation['title']}"):
                    meta = " · ".join(x for x in (citation.get("source"), citation.get("published_at")) if x)
                    st.caption(meta)
                    st.write(citation["text"][:1200])

    question = st.chat_input("e.g. What do my notes and filings say about AI data-center capex?")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the brain…"):
                answer = chat.ask(question, k=k, mode=mode)
            st.markdown(answer.text)
            citations = [
                {
                    "index": i,
                    "title": hit.title,
                    "source": hit.source,
                    "published_at": hit.published_at,
                    "url": hit.url,
                    "text": hit.text,
                }
                for i, hit in enumerate(answer.citations, 1)
            ]
            if citations:
                st.caption(f"{len(citations)} source(s) · {answer.backend} · {answer.elapsed_ms} ms")
                for citation in citations:
                    with st.expander(f"[{citation['index']}] {citation['title']}"):
                        meta = " · ".join(x for x in (citation["source"], citation["published_at"]) if x)
                        st.caption(meta)
                        st.write(citation["text"][:1200])
            if answer.connections:
                st.markdown("**Connections**")
                for connection in answer.connections:
                    badge = " · public+private" if connection["bridges_public_private"] else ""
                    with st.expander(
                        f"{connection['name']} ({connection['type']}) — "
                        f"{connection['doc_count']} doc(s){badge}"
                    ):
                        for doc in connection["documents"]:
                            st.write(f"- {doc['title']} · {doc['source']} · {doc.get('published_at') or ''}")
                        if connection["related"]:
                            st.caption(
                                "Related: " + ", ".join(
                                    f"{r['name']} ({r['weight']:g})" for r in connection["related"]
                                )
                            )
        st.session_state.messages.append(
            {"role": "assistant", "content": answer.text, "citations": citations}
        )
