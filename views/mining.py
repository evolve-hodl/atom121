"""Bitcoin network: hash rate and difficulty. Measurements only, no prices."""
import pandas as pd
import streamlit as st

from atom import ui
from atom.sources import crypto


@st.cache_data(show_spinner="Loading network data", ttl=3600)
def load():
    return crypto.hashrate("all"), crypto.difficulty_adjustments("all"), crypto.next_adjustment()


def delta(series: pd.Series, days: int):
    alt = series[series.index <= series.index[-1] - pd.Timedelta(days=days)]
    return (float(series.iloc[-1]) / float(alt.iloc[-1]) - 1) * 100 if len(alt) else None


ui.head("Bitcoin network", "Source: mempool.space. Hash rate as a 7-day average.")
try:
    hr, adjustments, upcoming = load()
except Exception as failed:
    st.error(f"Data currently unavailable: {failed}")
    st.stop()
hr7, last = hr["hashrate_ehs"].rolling(7).mean().dropna(), adjustments.iloc[-1]
for s, (title, value, text) in zip(st.columns(4), [
    ("Hash rate", ui.num(hr7.iloc[-1], " EH/s", 0, False), f"{ui.num(delta(hr7, 30), '%')} in 30 days"),
    ("Change in 1 year", ui.num(delta(hr7, 365), "%"), f"{ui.num(delta(hr7, 1095), '%')} in 3 years"),
    ("Last difficulty adjustment", ui.num(last["change_percent"], "%"), f"on {last['date']:%d %b %Y}"),
    ("Next one, according to mempool.space", ui.num(upcoming["estimated_change_percent"], "%"), f"around {upcoming['date']:%d %b %Y}"),
]):
    with s.container(border=True):
        st.metric(title, value)
        st.caption(text)
choice = st.segmented_control("Period", ["1 year", "3 years", "5 years"], default="3 years", label_visibility="collapsed") or "3 years"
st.caption("Hash rate in EH/s")
ui.lines({"Hash rate": (hr7[hr7.index >= hr7.index[-1] - pd.Timedelta(days=365 * int(choice[0]))], ui.BLUE)}, height_px=320, decimals=0)
