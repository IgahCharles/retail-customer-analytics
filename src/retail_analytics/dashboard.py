"""The interactive dashboard published with GitHub Pages (docs/index.html)."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs_version

BLUE, PURPLE, GREY = "#2563eb", "#7c3aed", "#98a2b3"
LAYOUT = dict(template="plotly_white", font=dict(family="Segoe UI, system-ui, sans-serif", size=13, color="#1d2433"),
              margin=dict(l=10, r=10, t=10, b=10), hoverlabel=dict(font_size=12), height=360,
              legend=dict(orientation="h", y=1.08, x=0))

CSS = """
:root{--bg:#f7f8fb;--panel:#fff;--text:#141a26;--muted:#667085;--border:#e3e7ee;--accent:#2563eb}
*{box-sizing:border-box}body{margin:0;font:15px/1.6 "Segoe UI",system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text)}
a{color:var(--accent)}.wrap{max-width:1180px;margin:0 auto;padding:0 22px}
header{background:linear-gradient(135deg,#0f1a3d,#2a1b5c);color:#fff;padding:42px 0 36px}
header h1{margin:0 0 6px;font-size:34px;letter-spacing:-.5px}header p{margin:0;color:#c9d4ee;max-width:820px}
header nav{margin-top:16px;display:flex;gap:16px;flex-wrap:wrap}header nav a{color:#fff;font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:-24px 0 8px}
.kpi{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:14px 16px;box-shadow:0 6px 20px rgba(16,24,40,.06)}
.kpi b{display:block;font-size:24px;letter-spacing:-.4px}.kpi span{color:var(--muted);font-size:13px}
@media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}}
section{background:var(--panel);border:1px solid var(--border);border-radius:16px;padding:20px 22px;margin:18px 0}
section h2{margin:0 0 4px;font-size:20px}section p.lead{margin:0 0 10px;color:var(--muted)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--border)}
th{color:var(--muted);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
footer{color:var(--muted);font-size:13px;padding:24px 0 40px}
"""


def _fig(fig: go.Figure, height: int | None = None) -> str:
    fig.update_layout(**LAYOUT)
    if height:
        fig.update_layout(height=height)
    return pio.to_html(fig, full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})


def monthly(monthly_revenue: pd.Series) -> str:
    fig = go.Figure(go.Bar(x=[p.strftime("%b %Y") for p in monthly_revenue.index], y=monthly_revenue.values,
                           marker_color=BLUE, hovertemplate="%{x}: £%{y:,.0f}<extra></extra>"))
    fig.update_yaxes(title="Revenue (£)", tickformat=",.0f")
    return _fig(fig)


def countries(by_country: pd.Series) -> str:
    s = by_country.iloc[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: £%{x:,.0f}<extra></extra>"))
    fig.update_xaxes(title="Revenue (£)", type="log")
    return _fig(fig)


def segments(summary: pd.DataFrame) -> str:
    s = summary.iloc[::-1]
    fig = go.Figure([
        go.Bar(name="Share of customers", y=s.index, x=s["share_of_customers"], orientation="h", marker_color=GREY,
               hovertemplate="%{y}: %{x:.1%} of customers<extra></extra>"),
        go.Bar(name="Share of revenue", y=s.index, x=s["share_of_revenue"], orientation="h", marker_color=BLUE,
               hovertemplate="%{y}: %{x:.1%} of revenue<extra></extra>"),
    ])
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickformat=".0%")
    return _fig(fig, 420)


def cohort(retention: pd.DataFrame, months: int = 12) -> str:
    r = retention.loc[:, 1:months]
    fig = go.Figure(go.Heatmap(z=r.values, x=[str(c) for c in r.columns], y=list(r.index), colorscale="Blues",
                               zmin=0, zmax=0.4, colorbar=dict(title="", tickformat=".0%"),
                               hovertemplate="Cohort %{y}, month %{x}: %{z:.1%}<extra></extra>"))
    fig.update_xaxes(title="Months since first purchase")
    fig.update_yaxes(autorange="reversed")
    return _fig(fig, 560)


def holdout(validation: pd.DataFrame) -> str:
    fig = go.Figure([
        go.Scatter(name="Actual", x=list(validation.index), y=validation["actual"], mode="lines+markers",
                   line=dict(color=GREY, width=3)),
        go.Scatter(name="BG/NBD prediction", x=list(validation.index), y=validation["predicted"],
                   mode="lines+markers", line=dict(color=BLUE, width=3)),
    ])
    fig.update_xaxes(title="Repeat purchases in the calibration period", type="category")
    fig.update_yaxes(title="Holdout purchases per customer")
    return _fig(fig)


def clv_segments(by_segment: pd.Series) -> str:
    s = by_segment.iloc[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=PURPLE,
                           hovertemplate="%{y}: median £%{x:,.0f}<extra></extra>"))
    fig.update_xaxes(title="Median 12-month CLV (£)")
    return _fig(fig, 420)


def table(df: pd.DataFrame, formats: dict) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            f = formats.get(c)
            v = f(r[c]) if f else html.escape(str(r[c]))
            cells.append(f'<td class="num">{v}</td>' if f else f"<td>{v}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def page(title: str, subtitle: str, links: list[tuple[str, str]], kpis: list[tuple[str, str]],
         sections: list[tuple[str, str, str]], footer: str) -> str:
    nav = "".join(f'<a href="{u}">{html.escape(t)}</a>' for t, u in links)
    cards = "".join(f'<div class="kpi"><b>{html.escape(v)}</b><span>{html.escape(k)}</span></div>' for k, v in kpis)
    body = "".join(f'<section><h2>{html.escape(h)}</h2><p class="lead">{lead}</p>{content}</section>'
                   for h, lead, content in sections)
    js = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><meta name="description" content="{html.escape(subtitle)}">
<script src="{js}" charset="utf-8"></script><style>{CSS}</style></head>
<body><header><div class="wrap"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p><nav>{nav}</nav></div></header>
<main class="wrap"><div class="kpis">{cards}</div>{body}</main>
<footer class="wrap">{footer}</footer></body></html>"""
