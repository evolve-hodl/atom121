"""Gemeinsames Aussehen: Farben, Diagramme, Kacheln. Wer das Design ändern will, macht das hier."""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Feste Bedeutung der Farben (auf Farbfehlsichtigkeit und Kontrast geprüft)
BLAU, ORANGE, TUERKIS, GELB = "#3987e5", "#d95926", "#199e70", "#c98500"
KLASSENFARBE = {"bebaut": ORANGE, "wasser": BLAU, "vegetation": TUERKIS, "offen": GELB}
KLASSENNAME = {"bebaut": "Bebaut", "offen": "Offener Boden", "vegetation": "Vegetation", "wasser": "Wasser"}
TEXT, TEXT2, LINIE, FLAECHE = "#e6ebf0", "#8d9aa8", "#222e3b", "#121a24"
GRUND, NULLLINIE, AKZENT = "#0a0f15", "#3a4a5c", "#4c94f0"
ZAHLENSCHRIFT = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

# Richtung einer Schlussfolgerung: Zeichen + Wort + Farbe, nie nur Farbe
RICHTUNG = {
    "gegenwind": ("▼", "Gegenwind", "#e66767"),
    "rueckenwind": ("▲", "Rückenwind", "#0ca30c"),
    "risiko": ("◆", "Angebotsrisiko", "#fab219"),
    "neutral": ("●", "Neutral", "#8b8b86"),
}
WIRKUNG = {"unter Druck": ("▼", "#e66767"), "gestützt": ("▲", "#0ca30c"), "unklar": ("●", "#8b8b86")}

CSS = f"""<style>
/* ---------- Grundgerüst ---------- */
.stApp {{ background: radial-gradient(1200px 600px at 70% -10%, #101a26 0%, {GRUND} 60%) fixed; }}
.block-container {{ max-width: 1240px; padding-top: 4.6rem; padding-bottom: 4rem; }}
::selection {{ background: rgba(76, 148, 240, .35); }}
* {{ scrollbar-width: thin; scrollbar-color: #2a3747 transparent; }}

/* ---------- Kopfzeile und Navigation ---------- */
header[data-testid="stHeader"] {{ background: rgba(10, 15, 21, .82); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  border-bottom: 1px solid {LINIE}; height: 3.25rem; }}
[data-testid="stLogo"] {{ height: 1.45rem; margin-right: .6rem; }}
a[data-testid="stTopNavLink"] {{ border-radius: 6px; padding: .3rem .7rem; transition: background .12s, color .12s; }}
a[data-testid="stTopNavLink"] p {{ font-size: .86rem; font-weight: 520; color: {TEXT2}; letter-spacing: .005em; }}
a[data-testid="stTopNavLink"]:hover {{ background: rgba(255, 255, 255, .05); }}
a[data-testid="stTopNavLink"]:hover p {{ color: {TEXT}; }}
a[data-testid="stTopNavLink"][aria-current="page"] {{ background: rgba(76, 148, 240, .14); box-shadow: inset 0 0 0 1px rgba(76, 148, 240, .35); }}
a[data-testid="stTopNavLink"][aria-current="page"] p {{ color: {TEXT}; font-weight: 600; }}

/* ---------- Schrift ---------- */
h1 {{ font-size: 1.7rem !important; font-weight: 650 !important; letter-spacing: -0.02em; padding-bottom: .15rem !important; }}
h2 {{ font-size: .78rem !important; font-weight: 650 !important; text-transform: uppercase; letter-spacing: .09em; color: {TEXT2} !important;
  padding-top: 2.2rem !important; padding-bottom: .55rem !important; border-bottom: 1px solid {LINIE}; margin-bottom: .9rem !important; }}
h3 {{ font-size: 1.08rem !important; font-weight: 620 !important; letter-spacing: -0.01em; }}
[data-testid="stCaptionContainer"] {{ color: {TEXT2}; }}
[data-testid="stMetricValue"] {{ font-family: {ZAHLENSCHRIFT}; font-size: 1.55rem; font-weight: 560; letter-spacing: -.02em; font-variant-numeric: tabular-nums; }}
[data-testid="stMetricLabel"] {{ color: {TEXT2}; }}
[data-testid="stMetricLabel"] p {{ font-size: .74rem; text-transform: uppercase; letter-spacing: .07em; font-weight: 600; }}

/* ---------- Flächen, Kacheln, Tabellen ---------- */
[data-testid="stExpander"] details {{ background: rgba(255, 255, 255, .015); }}
[data-testid="stExpander"] summary p {{ font-size: .86rem; color: {TEXT2}; }}
[data-testid="stExpander"] summary:hover p {{ color: {TEXT}; }}
[data-testid="stDataFrame"] {{ border-radius: 8px; overflow: hidden; }}
[data-testid="stAlert"] {{ border-radius: 8px; }}
.stButton button, .stFormSubmitButton button {{ font-weight: 560; transition: border-color .12s, background .12s; }}
.stButton button[kind="secondary"]:hover {{ border-color: {AKZENT}; }}

/* ---------- Auswertungsbausteine ---------- */
.a-lage {{ font-size: 1.35rem; line-height: 1.4; font-weight: 620; letter-spacing: -.012em; max-width: 50rem; margin: 1rem 0 1.4rem;
  padding-left: .9rem; border-left: 3px solid {AKZENT}; text-wrap: balance; }}
.a-kopf {{ display: flex; gap: .45rem; flex-wrap: wrap; align-items: center; color: {TEXT2}; font-size: .76rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: .06em; margin-bottom: .55rem; }}
.a-kopf > span {{ padding: .14rem .5rem; border: 1px solid {LINIE}; border-radius: 999px; background: rgba(255, 255, 255, .025); }}
.a-kopf > span span {{ border: 0; padding: 0; background: none; }}
.a-aussage {{ font-size: 1.12rem; font-weight: 630; line-height: 1.4; letter-spacing: -.01em; margin-bottom: .5rem; text-wrap: balance; }}
.a-text {{ color: {TEXT2}; line-height: 1.6; margin-bottom: .85rem; }}
.a-wirkung {{ display: grid; grid-template-columns: 1fr auto; gap: 0 1rem; font-size: .86rem; margin-bottom: .5rem; }}
.a-wirkung div {{ border-top: 1px solid {LINIE}; padding: .38rem 0; }}
.a-wirkung div:nth-child(even) {{ color: {TEXT2}; text-align: right; }}
.a-zahl {{ font-family: {ZAHLENSCHRIFT}; font-size: 2rem; font-weight: 560; line-height: 1.15; letter-spacing: -.03em; font-variant-numeric: tabular-nums; margin-top: .2rem; }}

/* ---------- Kartenseite: ganze Breite, Auswertung scrollt für sich ---------- */
.block-container:has(.st-key-feld) {{ max-width: none; padding: 4.05rem 1rem .5rem; }}
.st-key-feld {{ height: calc(100vh - 88px); overflow-y: auto; overflow-x: hidden; padding: 2px 10px 2px 6px; flex-wrap: nowrap; }}
.st-key-feld > * {{ flex-shrink: 0; }}
.st-key-feld .a-aussage {{ font-size: 1.05rem; padding: .2rem 0 0 .75rem; border-left: 3px solid {AKZENT}; }}
.st-key-feld [class*="st-key-t_"] button {{ justify-content: flex-start; text-align: left; padding: .65rem .85rem; background: {FLAECHE};
  border-color: {LINIE}; border-left: 3px solid #2a3747; border-radius: 8px; transition: border-color .12s, background .12s, transform .12s; }}
.st-key-feld [class*="st-key-t_"] button:hover {{ background: #16202c; border-color: #33455a; border-left-color: {AKZENT}; }}
.st-key-feld [class*="st-key-t_"] button > div {{ justify-content: flex-start; }}
.st-key-feld [class*="st-key-t_"] button p {{ color: {TEXT2}; font-size: .86rem; line-height: 1.5; }}
.st-key-feld [class*="st-key-t_"] button strong {{ color: {TEXT}; font-size: .9rem; font-weight: 640; }}
@media (max-width: 760px) {{ .st-key-feld {{ height: auto; }} }}
</style>"""


def kopf(titel: str, unterzeile: str = "") -> None:
    st.title(titel, anchor=False)
    if unterzeile:
        st.caption(unterzeile)


def zahl(wert, einheit: str = "", stellen: int = 1, vorzeichen: bool = True) -> str:
    """Deutsche Schreibweise: 1.234,5 mit Vorzeichen."""
    if wert is None or pd.isna(wert):
        return "keine Daten"
    wert = round(float(wert), stellen) + 0.0  # + 0.0 macht aus -0.0 eine 0.0
    text = f"{wert:{'+' if vorzeichen else ''},.{stellen}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".") + einheit


def wirkung_html(sektoren: dict[str, str]) -> str:
    zeilen = ""
    for name, w in sektoren.items():
        zeichen, farbe = WIRKUNG[w]
        zeilen += f'<div>{escape(name)}</div><div><span style="color:{farbe}">{zeichen}</span> {escape(w)}</div>'
    return f'<div class="a-wirkung">{zeilen}</div>'


def _grund(fig: go.Figure, hoehe: int, einheit: str) -> go.Figure:
    fig.update_layout(
        height=hoehe, margin=dict(l=8, r=12, t=12, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT2, size=12, family="Inter, -apple-system, sans-serif"), separators=",.", hovermode="x unified",
        hoverlabel=dict(bgcolor=FLAECHE, bordercolor="#33455a", font=dict(color=TEXT, family=ZAHLENSCHRIFT, size=12)),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None))
    fig.update_xaxes(showgrid=False, linecolor=LINIE, title=None)
    fig.update_yaxes(gridcolor=LINIE, gridwidth=1, zerolinecolor=NULLLINIE, zerolinewidth=1, title=None, ticksuffix=einheit)
    return fig


def linien(reihen: dict[str, tuple[pd.Series, str]], einheit: str = "", hoehe: int = 280, punkte: bool = False,
           band: float | None = None, stellen: int = 1) -> None:
    """Liniendiagramm. reihen = {Name: (Werte, Farbe)}. band = neutraler Bereich um 0."""
    fig = go.Figure()
    if band:
        fig.add_hrect(y0=-band, y1=band, fillcolor="#8b8b86", opacity=0.14, line_width=0)
    for name, (s, farbe) in reihen.items():
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines+markers" if punkte else "lines",
                                 line=dict(color=farbe, width=2), marker=dict(size=8, line=dict(width=2, color=FLAECHE)),
                                 hovertemplate=f"%{{y:,.{stellen}f}}{einheit}"))
    fig.update_layout(showlegend=len(reihen) > 1)
    st.plotly_chart(_grund(fig, hoehe, einheit), width="stretch", config={"displayModeBar": False})


def balken(namen: list[str], werte: list[float], einheit: str = " %") -> None:
    """Waagerechte Balken um die Nulllinie, eine Farbe, Wert am Ende."""
    fig = go.Figure(go.Bar(y=namen, x=werte, orientation="h", marker=dict(color=BLAU, cornerradius=4), width=0.55,
                           text=[zahl(w, einheit) for w in werte], textposition="outside", textfont=dict(color=TEXT),
                           cliponaxis=False, hovertemplate="%{y}: %{x:,.1f}" + einheit + "<extra></extra>"))
    _grund(fig, 60 + 32 * len(namen), "")
    rand = max(abs(min(werte)), abs(max(werte))) * 1.3
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor=LINIE, zeroline=True, zerolinecolor=NULLLINIE, ticksuffix=einheit,
                     range=[-rand if min(werte) < 0 else 0, rand if max(werte) > 0 else 0])
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def prozentspalten(df: pd.DataFrame) -> dict:
    """Einheitliches Zahlenformat für alle Prozent- und km²-Spalten."""
    formate = {}
    for c in df.columns:
        if "%" in c:
            formate[c] = st.column_config.NumberColumn(c, format="%+.1f")
        elif "km²" in c:
            formate[c] = st.column_config.NumberColumn(c, format="%+.2f" if "Änderung" in c or "pro Jahr" in c else "%.2f")
    return formate


def tabelle(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, hide_index=True, width="stretch", column_config=prozentspalten(df), **kw)
