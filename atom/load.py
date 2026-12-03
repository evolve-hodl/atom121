"""Data shared by the map and the other pages, kept in memory."""
import datetime as dt

import streamlit as st

from atom import world_pipeline
from atom.sources import geodata, wayback


@st.cache_data(show_spinner="Loading shipping and climate data. The first time takes about a minute.", ttl=3 * 3600)
def world() -> dict:
    return world_pipeline.compute()


@st.cache_data(show_spinner="Preparing map layers. The first time takes about a minute.", ttl=3 * 3600)
def layers(until: dt.date) -> dict:
    return geodata.build_all(until)


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def aerial_images() -> list[dict]:
    """The last version of the imagery archive per year, plus the very first one. Date = map release, not capture."""
    try:
        every = wayback.versions()
    except Exception as e:
        print(f"[wayback] {e!r}")
        return []
    per_year = {v["date"][:4]: v for v in every}
    entries = [every[0]] + [v for v in per_year.values() if v["number"] != every[0]["number"]]
    return [{"date": v["date"], "url": v["url"].replace("{level}", "{z}").replace("{row}", "{y}").replace("{col}", "{x}")} for v in entries]
