"""Visual helpers for the dashboard: CSS, HTML cards, plotly figures."""
import plotly.graph_objects as go

ACCENT, ACCENT2, BG, PANEL = "#00e5c0", "#7c5cff", "#0b1220", "#111b2e"
LEVEL_COLOR = {"LOW": "#22c55e", "MODERATE": "#eab308", "MEDIUM": "#eab308", "HIGH": "#f97316", "CRITICAL": "#ef4444"}

CSS = f"""
<style>
.block-container {{ padding-top: 1.2rem; max-width: 1500px; }}
.hero {{ background: linear-gradient(120deg, #0d2b3e 0%, #14213d 45%, #2a1a5e 100%); border:1px solid #23406b;
  border-radius: 18px; padding: 22px 28px; margin-bottom: 14px; position:relative; overflow:hidden; }}
.hero:after {{ content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
  background: radial-gradient(circle, {ACCENT}33, transparent 65%); }}
.hero h1 {{ margin:0; font-size: 1.9rem; letter-spacing:.3px; }}
.hero p {{ margin:.25rem 0 0; color:#9db3d1; }}
.kpi {{ background:{PANEL}; border:1px solid #1f3355; border-radius:14px; padding:14px 16px; height:100%;
  transition: transform .15s, border-color .15s; }}
.kpi:hover {{ transform: translateY(-3px); border-color:{ACCENT}; }}
.kpi .v {{ font-size:1.9rem; font-weight:700; line-height:1.1; }}
.kpi .l {{ color:#8fa5c6; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }}
.chip {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; font-weight:600; margin:2px 4px 2px 0;
  border:1px solid; }}
.chip.warn {{ color:#fbbf24; border-color:#fbbf2466; background:#fbbf2414; }}
.chip.ok {{ color:{ACCENT}; border-color:{ACCENT}66; background:{ACCENT}14; }}
.chip.off {{ color:#7b8aa5; border-color:#7b8aa544; background:#7b8aa510; }}
.flow {{ display:flex; flex-wrap:wrap; gap:10px; align-items:stretch; }}
.node {{ flex:1 1 150px; background:{PANEL}; border:1px solid #1f3355; border-radius:12px; padding:10px 12px; }}
.node.on {{ border-color:{ACCENT}88; box-shadow:0 0 14px {ACCENT}22; }}
.node.off {{ opacity:.55; border-style:dashed; }}
.node b {{ display:block; font-size:.85rem; }}
.node span {{ color:#8fa5c6; font-size:.72rem; }}
.arrow {{ align-self:center; color:{ACCENT}; font-size:1.3rem; }}
.alert {{ border-left:5px solid; background:{PANEL}; border-radius:10px; padding:12px 16px; margin-bottom:10px; }}
</style>
"""


def hero(title: str, sub: str) -> str:
    return f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>'


def kpi(label: str, value, color: str = "#e6edf7") -> str:
    return f'<div class="kpi"><div class="l">{label}</div><div class="v" style="color:{color}">{value}</div></div>'


def chip(text: str, kind: str = "warn") -> str:
    return f'<span class="chip {kind}">{text}</span>'


def flow_html(nodes) -> str:
    """nodes: [(title, subtitle, is_on)]"""
    parts = []
    for i, (t, s, on) in enumerate(nodes):
        parts.append(f'<div class="node {"on" if on else "off"}"><b>{t}</b><span>{s}</span></div>')
        if i < len(nodes) - 1:
            parts.append('<div class="arrow">➜</div>')
    return f'<div class="flow">{"".join(parts)}</div>'


def _layout(fig, h=320):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=40, b=10), font=dict(color="#cbd7ea"))
    return fig


def risk_gauge(level: str, confidence: float):
    idx = {"LOW": 0, "MEDIUM": 1, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3}.get(level, 0)
    fig = go.Figure(go.Indicator(mode="gauge+number", value=idx * 33.3 + 8, number={"suffix": "", "font": {"size": 1}},
        title={"text": f"<b>{level}</b><br><span style='font-size:.8em'>model confidence {confidence}%</span>"},
        gauge={"axis": {"range": [0, 100], "tickvals": [8, 41, 75, 108], "ticktext": ["LOW", "MED", "HIGH", "CRIT"]},
               "bar": {"color": LEVEL_COLOR.get(level, "#888")},
               "steps": [{"range": [0, 25], "color": "#14351f"}, {"range": [25, 50], "color": "#3a3512"},
                         {"range": [50, 75], "color": "#3d2410"}, {"range": [75, 100], "color": "#3d1414"}]}))
    return _layout(fig, 250)


def coverage_bar(records):
    fig = go.Figure(go.Bar(x=[r["image_name"] for r in records], y=[r["plastic_coverage_percent"] for r in records],
                           marker_color=[LEVEL_COLOR[r["pollution_level"]] for r in records],
                           customdata=[[r["object_count"], r["pollution_level"]] for r in records],
                           hovertemplate="%{x}<br>coverage %{y:.2f}%<br>%{customdata[0]} objects · %{customdata[1]}<extra></extra>"))
    fig.update_layout(title="Plastic coverage per image", yaxis_title="coverage %")
    return _layout(fig)


def donut(labels, values, title, colors=None):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=.62, marker=dict(colors=colors) if colors else None,
                           textinfo="label+value"))
    fig.update_layout(title=title, showlegend=False)
    return _layout(fig, 280)


def size_hist(areas):
    fig = go.Figure(go.Histogram(x=areas, nbinsx=20, marker_color=ACCENT2))
    fig.update_layout(title="Object size (px²)", xaxis_title="box area px²", yaxis_title="objects")
    return _layout(fig, 260)


def cluster_3d(df):
    import plotly.express as px
    fig = px.scatter_3d(df, x="plastic_count", y="plastic_coverage_percent", z="average_confidence",
                        color="pollution_cluster", hover_name="image_name",
                        color_discrete_map={"Low": "#22c55e", "Moderate": "#eab308", "High": "#f97316", "Critical": "#ef4444"})
    fig.update_traces(marker=dict(size=6, line=dict(width=1, color="#0b1220")))
    return _layout(fig, 430)


def k_curves(meta):
    ks = sorted(meta["silhouette_scores"])
    fig = go.Figure()
    fig.add_bar(x=ks, y=[meta["silhouette_scores"][k] for k in ks], name="silhouette", marker_color=ACCENT)
    fig.add_scatter(x=sorted(meta["inertias"]), y=[meta["inertias"][k] for k in sorted(meta["inertias"])],
                    name="inertia", yaxis="y2", line=dict(color=ACCENT2))
    fig.update_layout(title=f"K selection (chosen K={meta['best_k']})", yaxis2=dict(overlaying="y", side="right"),
                      xaxis_title="K")
    return _layout(fig, 300)


def ga_curve(history):
    fig = go.Figure(go.Scatter(y=history, mode="lines", line=dict(color=ACCENT, width=3), fill="tozeroy",
                               fillcolor="rgba(0,229,192,.10)"))
    fig.update_layout(title="Genetic-algorithm convergence (route cost)", xaxis_title="generation", yaxis_title="cost")
    return _layout(fig, 260)


def importance_bar(imp, title):
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h", marker_color=ACCENT2))
    fig.update_layout(title=title)
    return _layout(fig, 260)


def arena_bars(models):
    fig = go.Figure()
    for metric, col in (("precision", ACCENT), ("recall", ACCENT2), ("f1", "#f59e0b")):
        fig.add_bar(x=[m["label"] for m in models], y=[m.get(metric, 0) for m in models], name=metric, marker_color=col)
    fig.update_layout(barmode="group", title="Object-level detection @ IoU 0.5 (same images, same metric)", yaxis_range=[0, 1])
    return _layout(fig, 340)


def history_curve(hist, key_a, key_b, title):
    fig = go.Figure()
    fig.add_scatter(y=[h[key_a] for h in hist], name=key_a, line=dict(color=ACCENT))
    fig.add_scatter(y=[h[key_b] for h in hist], name=key_b, line=dict(color=ACCENT2))
    fig.update_layout(title=title, xaxis_title="epoch")
    return _layout(fig, 260)
