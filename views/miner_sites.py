"""Campuses of listed Bitcoin miners: monthly satellite measurements next to what the companies announced.

Measurements first, then the comparison with the stated schedule, clearly labelled as a hypothesis with its measured
reliability. No prices, no buy or sell wording.
"""
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from atom import cache, mining_monitor as mm, ui
from atom.analysis import indices
from atom.sources import satellite

USE = {"bitcoin": "Bitcoin mining", "ai_hpc": "AI/HPC data centre", "mixed": "Bitcoin mining and AI/HPC"}
KIND = {"announced_target": ("◆", "Stated target", ui.YELLOW), "reported_done": ("●", "Reported done", ui.TEAL),
        "reported_delay": ("▼", "Reported delay", "#e66767")}


@st.cache_data(show_spinner=False, ttl=3600)
def frame(site: dict, as_of: int) -> pd.DataFrame:
    """as_of = number of stored months, so a new download is picked up."""
    return mm.monthly(site)


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def picture(lat: float, lon: float, radius_km: float, period: str):
    key = cache.slug("miner_thumb", round(lat, 4), round(lon, 4), radius_km, period)
    image = cache.load_image(key)
    if image is None:
        image = satellite.load_image_for(lat, lon, None, radius_km, "sentinel2", attempts=2, min_valid=0.9, period=period, max_clouds=10)
        cache.save_image(key, image)
    if not image or image.get("empty"):
        return None, None
    rgb = indices.true_color(image["bands"]).copy()
    h, w = rgb.shape[:2]  # outline of the measured box (the image is 1.4 times wider)
    a, b = round(h * (1 - 1 / 1.4) / 2), round(h * (1 + 1 / 1.4) / 2)
    for t in range(2):
        rgb[a + t, a:b] = rgb[b - 1 - t, a:b] = rgb[a:b, a + t] = rgb[a:b, b - 1 - t] = (230, 60, 60)
    return rgb, image["meta"]["date"]


def stored_months(site: dict) -> int:
    return sum(len(mm.stored(site, p)) for p in ("radar", "optical", "heat"))


def chart(series: dict, site: dict, unit: str, height_px: int = 300, decimals: int = 0, band: tuple | None = None) -> None:
    """Raw monthly values as dots, the robust smooth line, the usual noise as a band, milestones as vertical lines."""
    fig = go.Figure()
    for name, (s, color, kind) in series.items():
        s = s.dropna()
        if s.empty:
            continue
        if kind == "dots":
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="markers", marker=dict(size=5, color=color, opacity=.55),
                                     hovertemplate=f"%{{y:,.{decimals}f}}{unit}"))
        else:
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines", line=dict(color=color, width=2.4),
                                     hovertemplate=f"%{{y:,.{decimals}f}}{unit}"))
    if band is not None:
        line, width = band
        fig.add_trace(go.Scatter(x=list(line.index) + list(line.index[::-1]), y=list(line + width) + list((line - width)[::-1]),
                                 fill="toself", fillcolor="rgba(139,139,134,.16)", line=dict(width=0), hoverinfo="skip", name="Usual noise (±1)"))
    for m in site["milestones"]:
        symbol, label, color = KIND[m["kind"]]
        when = mm.target_date(m["date"]) if m["kind"] == "announced_target" else pd.Timestamp(mm.target_date(m["date"]) if len(str(m["date"])) < 10 else m["date"])
        fig.add_vline(x=when, line=dict(color=color, width=1.2, dash="dot" if m["kind"] == "announced_target" else "solid"))
        fig.add_annotation(x=when, y=1, yref="paper", text=symbol, showarrow=False, font=dict(color=color, size=13), yshift=6,
                           hovertext=f"{label}: {m['event']} ({m['date']})")
    ui._backdrop(fig, height_px, unit)
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def milestone_legend() -> None:
    st.markdown('<div class="a-header">' + "".join(f'<span><span style="color:{c}">{s}</span> {n}</span>' for s, n, c in KIND.values())
                + '<span>Hover a symbol for the event</span></div>', unsafe_allow_html=True)


def overview(sites: list[dict]) -> pd.DataFrame:
    rows = []
    for s in sites:
        df = mm.monthly(s)
        sig = mm.construction_signal(df, df.index.max()) if not df.empty else {}
        nxt = [m for m in s["milestones"] if m["kind"] == "announced_target" and mm.target_date(m["date"]) >= pd.Timestamp.today().normalize()]
        rows.append({"Site": s["name"], "Operator": s["operator"], "Use": USE[s["use"]], "Stated MW": s.get("capacity_mw"),
                     "Location checked": "yes" if s["verified"] else "no",
                     "Radar change 12 mo (x noise)": round(sig["strong_m2"]["z"], 1) if "strong_m2" in sig else None,
                     "Optical change 12 mo (x noise)": round(sig["cleared_m2"]["z"], 1) if "cleared_m2" in sig else None,
                     "Next stated target": min((m["date"] for m in nxt), default="")})
    return pd.DataFrame(rows)


ui.head("Miner sites", "Campuses of listed Bitcoin miners, many being converted to AI data centres. Monthly satellite measurements next to the companies' own announcements.")
sites = mm.load_sites()
names = [s["name"] for s in sites]
site = sites[names.index(st.selectbox("Site", names, label_visibility="collapsed"))]
st.caption(f"{escape(site['operator'])} ({site['ticker']}). {USE[site['use']]}, stated capacity {ui.num(site.get('capacity_mw'), ' MW', 0, False) if site.get('capacity_mw') else 'not stated'}. "
           f"Measured box {2 * site['radius_km']:.1f} x {2 * site['radius_km']:.1f} km. "
           f"[Open in Google Maps](https://www.google.com/maps/@{site['lat']},{site['lon']},15z/data=!3m1!1e3)")
if not site["verified"]:
    st.warning(f"The location of this site is not confirmed on satellite imagery. Source: {site['location_source']}. The measurements may describe the wrong place.")

n = stored_months(site)
if n == 0:
    st.info("This site has not been measured yet. The first run loads about 90 months of radar, optical and heat data and takes 10 to 20 minutes.")
    if st.button("Measure now", type="primary"):
        with st.spinner("Loading satellite data. You can leave this page open."):
            mm.update(site)
        st.rerun()
    st.stop()
df = frame(site, n)

left, right = st.columns([1, 1], gap="large")
with left:
    # The images load last, so the measurements do not wait for them
    slots = [(col.empty(), label, period) for col, (label, period) in zip(st.columns(2), (
        ("2019", "2019-04-01/2019-10-31"), ("Latest", f"{(pd.Timestamp.today() - pd.DateOffset(months=8)).date()}/{pd.Timestamp.today().date()}")))]
    for slot, label, _ in slots:
        slot.caption(f"{label}: loading Sentinel-2 image")
with right:
    sig = mm.construction_signal(df, df.index.max())
    cols = st.columns(2)
    for col, (k, title) in zip(cols, (("strong_m2", "Strong radar area"), ("cleared_m2", "Built-up or bare"))):
        with col.container(border=True):
            last = df[k].dropna() if k in df else pd.Series(dtype=float)
            st.metric(title, ui.num(last.iloc[-1] / 1e4, " ha", 1, False) if len(last) else "no data")
            v = sig.get(k)
            st.caption(f"{ui.num(v['growth_m2'] / 1e4, ' ha', 1)} in 12 months, {ui.num(v['z'], 'x', 1, False)} the usual noise" if v else "too few months")
    with st.container(border=True):
        h = df["heat_diff_c"].dropna() if "heat_diff_c" in df else pd.Series(dtype=float)
        h12 = h[h.index > h.index.max() - pd.DateOffset(months=12)] if len(h) else h
        st.metric("Site warmer than surroundings", ui.num(h12.mean(), " °C", 1) if len(h12) else "no data")
        st.caption("Landsat surface temperature around 10:30, mean of the last 12 months of clear scenes, site minus a ring 1 to 3 km outside.")

st.header("Measured", anchor=False)
st.caption("The red square in the images above is the measured box.")
milestone_legend()
c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Strong radar backscatter", anchor=False)
    if "strong_m2" in df:
        s = df["strong_m2"] / 1e4
        chart({"Monthly": (s, ui.BLUE, "dots"), "Smoothed": (mm.smooth(s), ui.BLUE, "line")}, site, " ha", decimals=1, band=(mm.smooth(s).dropna(), mm.noise(s)))
    st.caption("Sentinel-1 at 20 m, always the same orbit, one image per month (the one closest to mid-month). Area brighter than -5 dB: metal roofs and walls, containers, substations. "
               "A proxy for new halls, not a count of buildings. Smoothed with a rolling median, the grey band is the usual month-to-month noise.")
with c2:
    st.subheader("Built-up or bare area", anchor=False)
    if "cleared_m2" in df:
        s = df["cleared_m2"] / 1e4
        chart({"Monthly": (s, ui.ORANGE, "dots"), "Smoothed": (mm.smooth(s), ui.ORANGE, "line")}, site, " ha", decimals=1, band=(mm.smooth(s).dropna(), mm.noise(s)))
    st.caption("Sentinel-2 from 2023, clearest image of the month, read at 20 m to save bandwidth, own land cover model. Built-up plus bare soil, because the model often swaps the two "
               "on construction sites and gravel pads. Dry months can make fields look bare.")
st.subheader("Heat: site minus surroundings", anchor=False)
scenes = mm.heat_scenes(site)
if len(scenes):
    chart({"Scene": (scenes["diff_c"], ui.ORANGE, "dots"), "Smoothed": (mm.smooth(df["heat_diff_c"]) if "heat_diff_c" in df else pd.Series(dtype=float), ui.ORANGE, "line")},
          site, " °C", 260, 1)
st.caption("Landsat 8/9, 100 m thermal band, around 10:30 local time. Mostly shows sun-heated roofs and gravel. "
           "Whether it can see machines switching on and off is tested below under “How reliable is this?”.")

st.header("Compared with the stated schedule", anchor=False)
st.caption("From here on this is an interpretation based on a fixed rule, not a measurement. Other explanations are always possible. Not investment advice.")
rel = mm.reliability()
hyps = mm.hypotheses(site, df)
if not hyps:
    st.info("No open or recent stated target for this site.")
for hyp in hyps:
    t = hyp["target"]
    with st.container(border=True):
        st.markdown(f'<div class="a-header"><span>{"Reported" if hyp.get("reported") else "Hypothesis"}</span><span>Target {escape(str(t["date"]))}</span>'
                    f'<span>{"in " + str(hyp["months_left"]) + " months" if hyp["months_left"] >= 0 else str(-hyp["months_left"]) + " months ago"}</span></div>'
                    f'<div class="a-statement">{escape(hyp["text"])}</div>'
                    f'<div class="a-text">Stated: {escape(t["event"])} (<a href="{escape(t["source_url"])}">source</a>)</div>', unsafe_allow_html=True)
        if hyp.get("reported"):
            continue
        if rel:
            p = rel["primary"]
            st.caption(f"Measured reliability of this rule: in {p['cases']} past projects it called “on track” or “behind” correctly in {p['hits']} cases "
                       f"({p['hit_rate'] * 100:.0f}%, 90% interval {p['ci90'][0] * 100:.0f} to {p['ci90'][1] * 100:.0f}%). Always saying “on track” would have scored "
                       f"{p['baseline_always_on_track'] * 100:.0f}%. {p['verdict']}")
        else:
            st.caption("This rule has not been backtested yet.")

st.subheader("Announcements", anchor=False)
st.dataframe(pd.DataFrame([{"Date": str(m["date"]), "Kind": KIND[m["kind"]][0] + " " + KIND[m["kind"]][1], "Event": m["event"],
                            "Announced": str(m.get("announced", "")), "Source": m["source_url"]} for m in site["milestones"]]),
             hide_index=True, width="stretch", column_config={"Source": st.column_config.LinkColumn("Source", display_text="open")})

with st.expander("How reliable is this?"):
    st.markdown(f"**Location:** {escape(site['location_source'])}.")
    if rel:
        p = rel["primary"]
        st.markdown(f"**Schedule rule:** {escape(rel['rule'])} Tested on {p['cases']} projects with a stated date and a later report: "
                    f"{p['hits']} correct ({p['hit_rate'] * 100:.0f}%). {escape(p['verdict'])}")
    heat = mm.HEAT_TEST_FILE.exists() and mm.heat_test()
    if heat:
        st.markdown(f"**Heat:** {escape(heat['answer'])}")
    st.markdown("**Radar** sees metal and walls through clouds. A finished hall does not grow further, so a flat line can mean "
                "“nothing built” or “building finished, work continues inside”.")

st.header("All sites", anchor=False)
st.caption("Change over the last 12 months in units of each site's usual month-to-month noise. Values above 2 count as visible construction.")
ui.table(overview(sites))

for slot, label, period in slots:
    try:
        rgb, day = picture(site["lat"], site["lon"], site["radius_km"] * 1.4, period)
    except Exception:
        rgb, day = None, None
    if rgb is None:
        slot.caption(f"{label}: no clear image")
    else:
        slot.image(rgb, caption=f"{label}: Sentinel-2, {day}", width="stretch")
