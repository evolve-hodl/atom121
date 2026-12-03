"""Shared look: colours, charts, tiles. This is the place to change the design."""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Fixed meaning of colours (checked for colour blindness and contrast)
BLUE, ORANGE, TEAL, YELLOW = "#3987e5", "#d95926", "#199e70", "#c98500"
CLASS_COLOR = {"built": ORANGE, "water": BLUE, "vegetation": TEAL, "bare": YELLOW}
CLASS_NAME = {"built": "Built-up", "bare": "Bare soil", "vegetation": "Vegetation", "water": "Water"}
TEXT, TEXT2, LINE, AREA = "#e6ebf0", "#8d9aa8", "#222e3b", "#121a24"
BACKDROP, ZERO_LINE, ACCENT = "#0a0f15", "#3a4a5c", "#4c94f0"
NUMBER_FONT = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

# Direction of a conclusion: symbol + word + colour, never colour alone
DIRECTION = {
    "headwind": ("▼", "Headwind", "#e66767"),
    "tailwind": ("▲", "Tailwind", "#0ca30c"),
    "risk": ("◆", "Supply risk", "#fab219"),
    "neutral": ("●", "Neutral", "#8b8b86"),
}
EFFECT = {"under pressure": ("▼", "#e66767"), "supported": ("▲", "#0ca30c"), "unclear": ("●", "#8b8b86")}

CSS = f"""<style>
/* ---------- Foundation ---------- */
.stApp {{ background: radial-gradient(1200px 600px at 70% -10%, #101a26 0%, {BACKDROP} 60%) fixed; }}
.block-container {{ max-width: 1240px; padding-top: 4.6rem; padding-bottom: 4rem; }}
::selection {{ background: rgba(76, 148, 240, .35); }}
* {{ scrollbar-width: thin; scrollbar-color: #2a3747 transparent; }}

/* ---------- Header and navigation ---------- */
header[data-testid="stHeader"] {{ background: rgba(10, 15, 21, .82); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  border-bottom: 1px solid {LINE}; height: 3.25rem; }}
[data-testid="stLogo"] {{ height: 1.45rem; margin-right: .6rem; }}
a[data-testid="stTopNavLink"] {{ border-radius: 6px; padding: .3rem .7rem; transition: background .12s, color .12s; }}
a[data-testid="stTopNavLink"] p {{ font-size: .86rem; font-weight: 520; color: {TEXT2}; letter-spacing: .005em; }}
a[data-testid="stTopNavLink"]:hover {{ background: rgba(255, 255, 255, .05); }}
a[data-testid="stTopNavLink"]:hover p {{ color: {TEXT}; }}
a[data-testid="stTopNavLink"][aria-current="page"] {{ background: rgba(76, 148, 240, .14); box-shadow: inset 0 0 0 1px rgba(76, 148, 240, .35); }}
a[data-testid="stTopNavLink"][aria-current="page"] p {{ color: {TEXT}; font-weight: 600; }}

/* ---------- Type ---------- */
h1 {{ font-size: 1.7rem !important; font-weight: 650 !important; letter-spacing: -0.02em; padding-bottom: .15rem !important; }}
h2 {{ font-size: .78rem !important; font-weight: 650 !important; text-transform: uppercase; letter-spacing: .09em; color: {TEXT2} !important;
  padding-top: 2.2rem !important; padding-bottom: .55rem !important; border-bottom: 1px solid {LINE}; margin-bottom: .9rem !important; }}
h3 {{ font-size: 1.08rem !important; font-weight: 620 !important; letter-spacing: -0.01em; }}
[data-testid="stCaptionContainer"] {{ color: {TEXT2}; }}
[data-testid="stMetricValue"] {{ font-family: {NUMBER_FONT}; font-size: 1.55rem; font-weight: 560; letter-spacing: -.02em; font-variant-numeric: tabular-nums; }}
[data-testid="stMetricLabel"] {{ color: {TEXT2}; }}
[data-testid="stMetricLabel"] p {{ font-size: .74rem; text-transform: uppercase; letter-spacing: .07em; font-weight: 600; }}

/* ---------- Surfaces, tiles, tables ---------- */
[data-testid="stExpander"] details {{ background: rgba(255, 255, 255, .015); }}
[data-testid="stExpander"] summary p {{ font-size: .86rem; color: {TEXT2}; }}
[data-testid="stExpander"] summary:hover p {{ color: {TEXT}; }}
[data-testid="stDataFrame"] {{ border-radius: 8px; overflow: hidden; }}
[data-testid="stAlert"] {{ border-radius: 8px; }}
.stButton button, .stFormSubmitButton button {{ font-weight: 560; transition: border-color .12s, background .12s; }}
.stButton button[kind="secondary"]:hover {{ border-color: {ACCENT}; }}

/* ---------- Analysis building blocks ---------- */
.a-situation {{ font-size: 1.35rem; line-height: 1.4; font-weight: 620; letter-spacing: -.012em; max-width: 50rem; margin: 1rem 0 1.4rem;
  padding-left: .9rem; border-left: 3px solid {ACCENT}; text-wrap: balance; }}
.a-header {{ display: flex; gap: .45rem; flex-wrap: wrap; align-items: center; color: {TEXT2}; font-size: .76rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: .06em; margin-bottom: .55rem; }}
.a-header > span {{ padding: .14rem .5rem; border: 1px solid {LINE}; border-radius: 999px; background: rgba(255, 255, 255, .025); }}
.a-header > span span {{ border: 0; padding: 0; background: none; }}
.a-statement {{ font-size: 1.12rem; font-weight: 630; line-height: 1.4; letter-spacing: -.01em; margin-bottom: .5rem; text-wrap: balance; }}
.a-text {{ color: {TEXT2}; line-height: 1.6; margin-bottom: .85rem; }}
.a-effect {{ display: grid; grid-template-columns: 1fr auto; gap: 0 1rem; font-size: .86rem; margin-bottom: .5rem; }}
.a-effect div {{ border-top: 1px solid {LINE}; padding: .38rem 0; }}
.a-effect div:nth-child(even) {{ color: {TEXT2}; text-align: right; }}
.a-number {{ font-family: {NUMBER_FONT}; font-size: 2rem; font-weight: 560; line-height: 1.15; letter-spacing: -.03em; font-variant-numeric: tabular-nums; margin-top: .2rem; }}

/* ---------- Map page: full width, the analysis scrolls on its own ---------- */
.block-container:has(.st-key-panel) {{ max-width: none; padding: 4.05rem 1rem .5rem; }}
.st-key-panel {{ height: calc(100vh - 88px); overflow-y: auto; overflow-x: hidden; padding: 2px 10px 2px 6px; flex-wrap: nowrap; }}
.st-key-panel > * {{ flex-shrink: 0; }}
.st-key-panel .a-statement {{ font-size: 1.05rem; padding: .2rem 0 0 .75rem; border-left: 3px solid {ACCENT}; }}
.st-key-panel [class*="st-key-t_"] button {{ justify-content: flex-start; text-align: left; padding: .65rem .85rem; background: {AREA};
  border-color: {LINE}; border-left: 3px solid #2a3747; border-radius: 8px; transition: border-color .12s, background .12s, transform .12s; }}
.st-key-panel [class*="st-key-t_"] button:hover {{ background: #16202c; border-color: #33455a; border-left-color: {ACCENT}; }}
.st-key-panel [class*="st-key-t_"] button > div {{ justify-content: flex-start; }}
.st-key-panel [class*="st-key-t_"] button p {{ color: {TEXT2}; font-size: .86rem; line-height: 1.5; }}
.st-key-panel [class*="st-key-t_"] button strong {{ color: {TEXT}; font-size: .9rem; font-weight: 640; }}
@media (max-width: 760px) {{ .st-key-panel {{ height: auto; }} }}
</style>"""


def head(title: str, subtitle: str = "") -> None:
    st.title(title, anchor=False)
    if subtitle:
        st.caption(subtitle)


def num(value, unit: str = "", decimals: int = 1, signed: bool = True) -> str:
    """English notation: 1,234.5 with sign."""
    if value is None or pd.isna(value):
        return "no data"
    value = round(float(value), decimals) + 0.0  # + 0.0 turns -0.0 into 0.0
    text = f"{value:{'+' if signed else ''},.{decimals}f}"
    return text + unit


def effect_html(sectors: dict[str, str]) -> str:
    rows = ""
    for name, w in sectors.items():
        symbol, color = EFFECT[w]
        rows += f'<div>{escape(name)}</div><div><span style="color:{color}">{symbol}</span> {escape(w)}</div>'
    return f'<div class="a-effect">{rows}</div>'


def _backdrop(fig: go.Figure, height_px: int, unit: str) -> go.Figure:
    fig.update_layout(
        height=height_px, margin=dict(l=8, r=12, t=12, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT2, size=12, family="Inter, -apple-system, sans-serif"), separators=".,", hovermode="x unified",
        hoverlabel=dict(bgcolor=AREA, bordercolor="#33455a", font=dict(color=TEXT, family=NUMBER_FONT, size=12)),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None))
    fig.update_xaxes(showgrid=False, linecolor=LINE, title=None)
    fig.update_yaxes(gridcolor=LINE, gridwidth=1, zerolinecolor=ZERO_LINE, zerolinewidth=1, title=None, ticksuffix=unit)
    return fig


def lines(series_map: dict[str, tuple[pd.Series, str]], unit: str = "", height_px: int = 280, points: bool = False,
           band: float | None = None, decimals: int = 1) -> None:
    """Line chart. series_map = {name: (values, colour)}. band = neutral range around 0."""
    fig = go.Figure()
    if band:
        fig.add_hrect(y0=-band, y1=band, fillcolor="#8b8b86", opacity=0.14, line_width=0)
    for name, (s, color) in series_map.items():
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines+markers" if points else "lines",
                                 line=dict(color=color, width=2), marker=dict(size=8, line=dict(width=2, color=AREA)),
                                 hovertemplate=f"%{{y:,.{decimals}f}}{unit}"))
    fig.update_layout(showlegend=len(series_map) > 1)
    st.plotly_chart(_backdrop(fig, height_px, unit), width="stretch", config={"displayModeBar": False})


def bars(names: list[str], values: list[float], unit: str = "%") -> None:
    """Horizontal bars around the zero line, one colour, value at the end."""
    fig = go.Figure(go.Bar(y=names, x=values, orientation="h", marker=dict(color=BLUE, cornerradius=4), width=0.55,
                           text=[num(w, unit) for w in values], textposition="outside", textfont=dict(color=TEXT),
                           cliponaxis=False, hovertemplate="%{y}: %{x:,.1f}" + unit + "<extra></extra>"))
    _backdrop(fig, 60 + 32 * len(names), "")
    pad_edges = max(abs(min(values)), abs(max(values))) * 1.3
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor=LINE, zeroline=True, zerolinecolor=ZERO_LINE, ticksuffix=unit,
                     range=[-pad_edges if min(values) < 0 else 0, pad_edges if max(values) > 0 else 0])
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def percent_columns(df: pd.DataFrame) -> dict:
    """Uniform number format for all percent and km² columns."""
    column_formats = {}
    for c in df.columns:
        if "%" in c:
            column_formats[c] = st.column_config.NumberColumn(c, format="%+.1f")
        elif "km²" in c:
            column_formats[c] = st.column_config.NumberColumn(c, format="%+.2f" if "Change" in c or "per year" in c else "%.2f")
    return column_formats


def table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, hide_index=True, width="stretch", column_config=percent_columns(df), **kw)
