"""Monthly satellite time series for the campuses of listed Bitcoin miners, compared with what the companies announced.

No model is trained here. The existing land cover model is only applied.

Per site and month (from 2019 or the first available image):
  radar     Sentinel-1 RTC at 20 m, always the same relative orbit, one image per month (closest to mid-month):
            area with VV above -5 dB in m² ("strong backscatter area", a proxy for metal halls) and mean VV in dB
  optical   Sentinel-2 from 2023, the clearest image of the month with less than 20 % cloud over the scene, read at 20 m:
            built-up and bare-soil area in m² from the land cover model (index rules if the weights are missing)
  heat      Landsat 8/9 surface temperature, up to two scenes per month: site mean minus a ring 1 to 3 km
            outside the site box (°C), with the scene date. Measured around 10:30 local time at 100 m (resampled to 30 m)

Everything is cached in data/cache/ (see atom/cache.py), one entry per site and month, so a run can stop and resume.

Sources: Microsoft Planetary Computer (no account). Sentinel-1 RTC and Sentinel-2: Copernicus, CC BY 4.0.
Landsat: USGS, public domain. Milestones: company press releases and filings, links in config/mining_sites.yaml.
"""
from __future__ import annotations

import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer
import yaml
from rasterio.enums import Resampling

from atom import cache
from atom.sources import satellite

ROOT = Path(__file__).resolve().parent.parent
SITES_FILE = ROOT / "config" / "mining_sites.yaml"
BACKTEST_FILE = ROOT / "models" / "mining_backtest.json"
HEAT_TEST_FILE = ROOT / "models" / "mining_heat_test.json"
FIRST_MONTH = "2019-01"
STRONG = 0.316          # VV linear, = -5 dB: typical for buildings and metal
RADAR_M = 20            # pixel size read for radar (m). 20 m reads the file's first overview: 4x less data than 10 m
OPTICAL_M = 20          # Sentinel-2 read at 20 m (overview) and doubled to the 10 m grid the model expects, to save bandwidth
OPTICAL_FIRST = "2023-01"  # Sentinel-2 is the costly part (7 files per image); radar and heat start in 2019
HEAT_RING_KM = (1.0, 3.0)  # ring from r+1 to r+3 km from the centre, i.e. 2 to 4 km for a 1 km site
SECTION = "mining_sites"
# Cache folder per part. The suffix changes when the way of measuring changes, so old results are not mixed in.
PART = {"radar": "mining_sites_radar20", "optical": "mining_sites_optical20", "heat": "mining_sites_heat"}


# ---------------------------------------------------------------- sites

def load_sites() -> list[dict]:
    d = yaml.safe_load(SITES_FILE.read_text())
    sites = []
    for s in d["sites"]:
        s = {"radius_km": 1.0, "milestones": [], "verified": False, **s}
        for m in s["milestones"]:
            m["date"] = str(m["date"])
        sites.append(s)
    return sites


def site_by_name(name: str) -> dict:
    return next(s for s in load_sites() if s["name"] == name)


def _key(site: dict) -> str:
    return cache.slug(site["name"], round(site["lat"], 4), round(site["lon"], 4), site["radius_km"])


def months(first: str = FIRST_MONTH, last: str | None = None) -> list[str]:
    """Complete months only: the current month is still open."""
    end = pd.Period(last, "M") if last else pd.Period(dt.date.today(), "M") - 1
    return [str(p) for p in pd.period_range(pd.Period(first, "M"), end, freq="M")]


def _period(month: str) -> str:
    p = pd.Period(month, "M")
    return f"{p.start_time.date()}/{p.end_time.date()}"


def _place(site: dict, half_km: float | None = None) -> dict:
    return {"lat": site["lat"], "lon": site["lon"], "half_width_km": half_km or site["radius_km"]}


# ---------------------------------------------------------------- reading with fresh links

def _search(collection: str, site: dict, period: str, **kw) -> list:
    point = {"type": "Point", "coordinates": [site["lon"], site["lat"]]}
    return list(satellite.catalog().search(collections=[collection], intersects=point, datetime=period, max_items=1000, **kw).items())


def _href(item, asset: str) -> str:
    """Signed links expire after about an hour. Long runs sign the bare link again before every read (tokens are cached by the library)."""
    return planetary_computer.sign(item.assets[asset].href.split("?")[0])


def _read(item, asset: str, bbox, shape, method) -> np.ndarray | None:
    for attempt in range(3):
        try:
            return satellite._read_window_area(_href(item, asset), bbox, shape, method)
        except Exception as e:
            if attempt == 2:
                print(f"[mining] {item.id} {asset}: {type(e).__name__} {e}", flush=True)
    return None


def _item_index(collection: str, site: dict, first: str, query: dict | None = None) -> dict[str, list]:
    """All scenes over the point since `first`, grouped by month. Searched year by year (the API pages slowly)."""
    out = defaultdict(list)
    y0, y1 = int(first[:4]), dt.date.today().year
    for y in range(y0, y1 + 1):
        for i in _search(collection, site, f"{y}-01-01/{y}-12-31", **({"query": query} if query else {})):
            out[i.datetime.strftime("%Y-%m")].append(i)
    return out


# ---------------------------------------------------------------- radar

def _choose_orbit(site: dict, by_month: dict) -> int | None:
    """The relative orbit with the most scenes that cover the whole box (checked on two sample scenes)."""
    num = Counter(i.properties["sat:relative_orbit"] for its in by_month.values() for i in its if "vv" in i.assets)
    bbox = satellite.bbox_around_point(site["lat"], site["lon"], site["radius_km"])
    n = round(2000 * site["radius_km"] / RADAR_M)
    for orbit, _ in num.most_common():
        sample = [i for its in by_month.values() for i in its if i.properties["sat:relative_orbit"] == orbit][-2:]
        ok = 0
        for i in sample:
            a = _read(i, "vv", bbox, (n, n), Resampling.average)
            ok += a is not None and float(np.mean(a > 0)) > 0.95
        if ok == len(sample):
            return orbit
    return None


def _radar_month(site: dict, items: list) -> dict | None:
    bbox = satellite.bbox_around_point(site["lat"], site["lon"], site["radius_km"])
    n = round(2000 * site["radius_km"] / RADAR_M)
    items = sorted(items, key=lambda i: i.datetime)
    # One image per month, the one closest to mid-month (radar files are slow to read). Months with a failed read try the next one.
    picked = sorted(items, key=lambda i: abs(i.datetime.day - 15))[:2]
    stack, used, failed = [], [], 0
    for i in picked:
        if stack:
            break
        a = _read(i, "vv", bbox, (n, n), Resampling.average)
        if a is None:
            failed += 1
            continue
        a = a.astype(np.float32)
        a[a <= 0] = np.nan
        if np.isfinite(a).mean() > 0.95:
            stack.append(a)
            used.append(i.datetime.date().isoformat())
    if not stack:
        if failed:
            raise RuntimeError("radar reads failed")  # not stored, tried again next time
        return None
    med = np.nanmedian(np.stack(stack), 0)
    pixel_m2 = (2000 * site["radius_km"] / n) ** 2
    return {"strong_m2": float(np.nansum(med > STRONG) * pixel_m2), "vv_db": float(10 * np.log10(np.nanmean(med))),
            "images": len(stack), "dates": used}


def radar_tasks(site: dict, first: str = FIRST_MONTH) -> dict:
    key = _key(site)
    meta = cache.load_json(SECTION + "_meta", key) or {}
    todo = [m for m in months(first) if m not in (cache.load_json(PART["radar"], key) or {})]
    if not todo:
        return {}
    by_month = _item_index("sentinel-1-rtc", site, first)
    if "orbit" not in meta:
        meta["orbit"] = _choose_orbit(site, by_month)
        cache.save_json(SECTION + "_meta", key, meta)
    orbit = meta["orbit"]
    if orbit is None:
        return {}
    return {m: (lambda m=m: _radar_month(site, [i for i in by_month.get(m, []) if i.properties["sat:relative_orbit"] == orbit and "vv" in i.assets])) for m in todo}


# ---------------------------------------------------------------- Sentinel-2 built-up area

def _load_s2(item, site: dict) -> dict:
    """Sentinel-2 bands as reflectance like satellite.load_scene, but read at OPTICAL_M and doubled back to 10 m pixels."""
    sen = satellite.SENSORS["sentinel2"]
    bbox = satellite.bbox_around_point(site["lat"], site["lon"], site["radius_km"])
    n = max(16, round(2000 * site["radius_km"] / OPTICAL_M))
    f = OPTICAL_M // 10

    def up(a):
        return np.repeat(np.repeat(a, f, 0), f, 1)
    scl = _read(item, sen["mask"], bbox, (n, n), Resampling.nearest)
    if scl is None:
        raise RuntimeError("scene class layer unreadable")
    invalid = satellite._keep_bright_roofs(satellite._mask_invalid(scl, "sentinel2"), scl, max_pixels=5000 // (f * f))
    factor, offset = satellite._scaling(item, "sentinel2")
    bands = {}
    for name, asset in sen["bands"].items():
        raw = _read(item, asset, bbox, (n, n), Resampling.average)
        if raw is None:
            raise RuntimeError(f"{asset} unreadable")
        raw = raw.astype(np.float32)
        v = raw * factor + offset
        v[(raw == 0) | invalid] = np.nan
        bands[name] = up(np.clip(v, -0.05, 1.5))
    valid = float(np.mean(~np.isnan(bands["red"])))
    return {"bands": bands, "meta": {"id": item.id, "date": item.datetime.date().isoformat(), "sensor": "sentinel2", "valid_share": round(valid, 3),
                                     "radius_km": site["radius_km"], "resolution_m": 10, "read_at_m": OPTICAL_M}}


def _optical_month(site: dict, items: list) -> dict | None:
    from atom import model
    failed = 0
    for item in sorted(items, key=lambda i: i.properties.get("eo:cloud_cover", 100))[:3]:
        try:
            image = _load_s2(item, site)
        except Exception as e:
            print(f"[mining] {item.id}: {type(e).__name__}", flush=True)
            failed += 1
            continue
        if image["meta"]["valid_share"] < 0.85:
            continue
        k = model.classes(image)
        pixel_m2 = 100.0
        out = {name: float(k[name].sum() * pixel_m2) for name in ("built", "bare", "vegetation", "water") if name in k}
        return {"built_m2": out["built"], "bare_m2": out.get("bare", 0.0), "valid_share": image["meta"]["valid_share"],
                "date": image["meta"]["date"], "scene": item.id, "model": "land_cover_v2" if model.second_version("sentinel2") else
                ("land_cover" if model.available("sentinel2") else "index_rules")}
    if failed:
        raise RuntimeError("optical reads failed")
    return None


def optical_tasks(site: dict, first: str = OPTICAL_FIRST) -> dict:
    key = _key(site)
    first = max(first, OPTICAL_FIRST)
    todo = [m for m in months(first) if m not in (cache.load_json(PART["optical"], key) or {})]
    if not todo:
        return {}
    by_month = _item_index("sentinel-2-l2a", site, first, {"eo:cloud_cover": {"lt": 20}})
    return {m: (lambda m=m: _optical_month(site, by_month.get(m, []))) for m in todo}


# ---------------------------------------------------------------- Landsat heat

def _heat_scene(site: dict, item) -> dict | None:
    r = site["radius_km"]
    outer = r + HEAT_RING_KM[1]
    bbox = satellite.bbox_around_point(site["lat"], site["lon"], outer)
    n = round(2000 * outer / 30)
    q = _read(item, "qa_pixel", bbox, (n, n), Resampling.nearest)
    a = _read(item, "lwir11", bbox, (n, n), Resampling.bilinear)
    if q is None or a is None:
        raise RuntimeError("heat reads failed")  # not stored, tried again next time
    a = a.astype(np.float32)
    water = (q.astype(np.uint16) & (1 << 7)) != 0
    ok = ~satellite._mask_invalid(q, "landsat") & (a > 0) & ~water
    c = np.where(ok, a * 0.00341802 + 149.0 - 273.15, np.nan)
    # distance from the centre in km, square site box and round ring
    y, x = (np.mgrid[0:n, 0:n] + 0.5) * (2 * outer / n) - outer
    box = (np.abs(x) <= r) & (np.abs(y) <= r)
    d = np.hypot(x, y)
    ring = (d >= r + HEAT_RING_KM[0]) & (d <= outer)
    if np.isfinite(c[box]).mean() < 0.7 or np.isfinite(c[ring]).mean() < 0.5:
        return None
    return {"date": item.datetime.date().isoformat(), "time_utc": item.datetime.strftime("%H:%M"), "platform": item.properties.get("platform"),
            "site_c": float(np.nanmean(c[box])), "ring_c": float(np.nanmedian(c[ring])), "diff_c": float(np.nanmean(c[box]) - np.nanmedian(c[ring])),
            "site_p90_c": float(np.nanpercentile(c[box], 90)), "clouds": item.properties.get("eo:cloud_cover")}


def _heat_month(site: dict, items: list, per_month: int) -> list:
    out = []
    for item in sorted(items, key=lambda i: i.properties.get("eo:cloud_cover", 100)):
        if "lwir11" not in item.assets:
            continue
        v = _heat_scene(site, item)
        if v:
            out.append(v)
        if len(out) >= per_month:
            break
    return sorted(out, key=lambda v: v["date"])


def heat_tasks(site: dict, first: str = FIRST_MONTH, per_month: int = 2) -> dict:
    key = _key(site) + (f"_n{per_month}" if per_month != 2 else "")
    todo = [m for m in months(first) if m not in (cache.load_json(PART["heat"], key) or {})]
    if not todo:
        return {}
    by_month = _item_index("landsat-c2-l2", site, first, {"eo:cloud_cover": {"lt": 40}, "platform": {"in": ["landsat-8", "landsat-9"]}})
    return {m: (lambda m=m: _heat_month(site, by_month.get(m, []), per_month)) for m in todo}


# ---------------------------------------------------------------- collecting

def update(site: dict, parts=("radar", "optical", "heat"), first: str = FIRST_MONTH, parallel: int = 4, heat_per_month: int = 2) -> None:
    """Fetch what is missing for a site. Months that fail stay missing and are tried again next time."""
    key = _key(site)
    makers = {"radar": lambda: radar_tasks(site, first), "optical": lambda: optical_tasks(site, first),
              "heat": lambda: heat_tasks(site, first, heat_per_month)}
    for part in parts:
        tasks = makers[part]()
        if not tasks:
            continue
        section_key = key + (f"_n{heat_per_month}" if part == "heat" and heat_per_month != 2 else "")
        try:
            cache.collect(PART[part], section_key, tasks, parallel=parallel, attempts=2)
        except RuntimeError as e:
            print(f"[mining] {site['name']} {part}: {e}", flush=True)


def stored(site: dict, part: str, heat_per_month: int = 2) -> dict:
    key = _key(site) + (f"_n{heat_per_month}" if part == "heat" and heat_per_month != 2 else "")
    return cache.load_json(PART[part], key) or {}


def monthly(site: dict) -> pd.DataFrame:
    """One row per month: strong_m2, vv_db, built_m2, bare_m2, cleared_m2 (built + bare), heat_diff_c (mean of the month's scenes). Gaps are NaN."""
    r, o, h = stored(site, "radar"), stored(site, "optical"), stored(site, "heat")
    rows = {}
    for m in sorted(set(r) | set(o) | set(h)):
        row = {}
        if r.get(m):
            row |= {"strong_m2": r[m]["strong_m2"], "vv_db": r[m]["vv_db"]}
        if o.get(m):
            row |= {"built_m2": o[m]["built_m2"], "bare_m2": o[m]["bare_m2"], "cleared_m2": o[m]["built_m2"] + o[m]["bare_m2"],
                    "optical_date": o[m]["date"]}
        if h.get(m):
            row |= {"heat_diff_c": float(np.mean([v["diff_c"] for v in h[m]])), "heat_scenes": len(h[m])}
        rows[pd.Period(m, "M").to_timestamp()] = row
    df = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    if not df.empty:
        df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="MS"))
    return df


def heat_scenes(site: dict, heat_per_month: int = 2) -> pd.DataFrame:
    h = stored(site, "heat", heat_per_month)
    rows = [v for m in sorted(h) for v in (h[m] or [])]
    return pd.DataFrame(rows).assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date") if rows else pd.DataFrame()


# ---------------------------------------------------------------- smoothing and change

def smooth(s: pd.Series) -> pd.Series:
    """Robust smoother: centred rolling median over 5 months, then a 3-month mean. Gaps are bridged up to 2 months."""
    s = s.astype(float)
    m = s.interpolate(limit=2, limit_area="inside").rolling(5, center=True, min_periods=3).median()
    return m.rolling(3, center=True, min_periods=2).mean()


def noise(s: pd.Series) -> float:
    """The usual month-to-month noise: robust standard deviation (1.4826 x MAD) of the residuals around the smooth line."""
    res = (s - smooth(s)).dropna()
    if len(res) < 6:
        return float("nan")
    return float(1.4826 * np.median(np.abs(res - np.median(res))))


def growth(s: pd.Series, at: pd.Timestamp, months_back: int) -> float:
    """Change of the smooth line over `months_back` months up to `at`, using only values up to `at` (no look-ahead)."""
    past = s[s.index <= at]
    sm = smooth(past)
    sm = sm.dropna()
    if sm.empty:
        return float("nan")
    end = sm.index[-1]
    start = sm[sm.index <= end - pd.DateOffset(months=months_back)]
    return float(sm.iloc[-1] - start.iloc[-1]) if len(start) else float("nan")


# ---------------------------------------------------------------- hypotheses

# Built-up alone jumps between months (bright soil and roofs are confused), built-up plus bare soil is steadier.
SIGNALS = {"strong_m2": "radar strong-backscatter area", "cleared_m2": "built-up or bare area (Sentinel-2)"}
THRESHOLD_Z = 2.0  # fixed before the backtest was run


def construction_signal(df: pd.DataFrame, at: pd.Timestamp, window: int = 12) -> dict:
    """Standardised growth (in units of the usual noise) of each signal over `window` months up to `at`. Only data up to `at` is used."""
    out = {}
    for col in SIGNALS:
        if col not in df:
            continue
        s = df[col][df.index <= at]
        if s.dropna().shape[0] < 12 or s.dropna().index.max() < at - pd.DateOffset(months=3):
            continue  # too few months, or nothing recent
        sd = noise(s)
        g = growth(s, at, window)
        g3 = growth(s, at, 3)
        if not np.isfinite(sd) or sd <= 0 or not np.isfinite(g):
            continue
        out[col] = {"growth_m2": g, "growth_3m_m2": g3, "noise_m2": sd, "z": g / sd, "z_3m": g3 / sd if np.isfinite(g3) else float("nan")}
    return out


def visible_construction(signal: dict) -> bool | None:
    """Pre-registered rule: visible construction if either signal grew by at least 2x its usual noise in the 12 months."""
    if not signal:
        return None
    return any(v["z"] >= THRESHOLD_Z for v in signal.values())


def reliability() -> dict | None:
    return json.loads(BACKTEST_FILE.read_text()) if BACKTEST_FILE.exists() else None


def heat_test() -> dict | None:
    return json.loads(HEAT_TEST_FILE.read_text()) if HEAT_TEST_FILE.exists() else None


def hypotheses(site: dict, df: pd.DataFrame, as_of: pd.Timestamp | None = None) -> list[dict]:
    """One hypothesis per stated target that is still open or recent. Wording is deliberately neutral, never advice."""
    as_of = as_of or (df.index.max() if not df.empty else pd.Timestamp.today())
    out = []
    targets = [m for m in site["milestones"] if m["kind"] == "announced_target"]
    sig = construction_signal(df, as_of)
    vis = visible_construction(sig)
    for t in targets:
        when = target_date(t["date"])
        if when < as_of - pd.DateOffset(months=6):
            continue  # old targets: compare with what was reported instead
        months_left = (when.year - as_of.year) * 12 + when.month - as_of.month
        recent = {k: v["z_3m"] for k, v in sig.items()}
        later = [m for m in site["milestones"] if m["kind"] in ("reported_done", "reported_delay")
                 and str(m.get("announced", m["date"])) > str(t.get("announced", "")) and pd.Timestamp(str(m.get("announced", m["date"]))) <= as_of + pd.DateOffset(months=1)
                 and target_date(m["date"]) <= when + pd.DateOffset(months=9)]
        if later:
            m = later[0]
            out.append({"target": t, "months_left": months_left, "signal": sig, "reported": m,
                        "text": ("The company has since reported it done" if m["kind"] == "reported_done" else "The company has since reported a delay")
                        + f" ({m['date']}). No hypothesis needed."})
            continue
        if vis is None:
            text = "Not enough clear images yet to judge visible construction."
        elif vis:
            text = "Visible construction in the last 12 months, consistent with work towards the stated schedule."
        elif months_left <= 3:
            text = "Little visible change in the 12 months before the stated target."
        else:
            text = "Little visible change so far. The target is still more than 3 months away."
        if vis and months_left <= 3 and recent and max(recent.values()) < 1:
            text += " Little further visible change in the last 3 months (can also mean the buildings are finished and fit-out continues inside)."
        out.append({"target": t, "months_left": months_left, "text": text, "signal": sig})
    return out


def target_date(text: str) -> pd.Timestamp:
    """'2026-05', '2026-05-31', '2026-Q2' or '2026-H2' -> last day of that period."""
    text = str(text)
    if "Q" in text:
        y, q = text.split("-Q")
        return pd.Period(f"{y}Q{q}", "Q").end_time.normalize()
    if "H" in text:
        y, h = text.split("-H")
        return pd.Period(f"{y}-{6 * int(h):02d}", "M").end_time.normalize()
    if len(text) == 7:
        return pd.Period(text, "M").end_time.normalize()
    if len(text) == 4:
        return pd.Timestamp(f"{text}-12-31")
    return pd.Timestamp(text)


if __name__ == "__main__":
    # python -m atom.mining_monitor [--parts radar,optical,heat] [site name ...]
    import sys
    args = sys.argv[1:]
    parts = ("radar", "optical", "heat")
    if args[:1] == ["--parts"]:
        parts, args = tuple(args[1].split(",")), args[2:]
    order = {n: i for i, n in enumerate(args)}
    for s in sorted((s for s in load_sites() if not args or s["name"] in order), key=lambda s: order.get(s["name"], 0)):
        print(f"== {s['name']} {','.join(parts)}", flush=True)
        update(s, parts=parts, parallel=16 if parts == ("radar",) else 8)
