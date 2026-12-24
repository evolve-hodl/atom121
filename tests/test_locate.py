"""Site search: the stored numbers fit together, and the arithmetic of the page does what it says. No internet, no models."""
import gzip
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
INFO = json.loads((ROOT / "static/locate/criteria.json").read_text())
N, RAW = INFO["squares"], gzip.decompress((ROOT / "static/locate/squares.bin.gz").read_bytes())
BY = {c["id"]: c for c in INFO["criteria"]}


def columns():
    out, at = {}, 0
    for k in ("row", "col", "region", "town"):
        out[k], at = np.frombuffer(RAW, "<u2", N, at), at + 2 * N
    out["country"], at = np.frombuffer(RAW, "u1", N, at), at + N
    for c in INFO["criteria"]:
        if "countries" not in c:
            out[c["id"]], at = np.frombuffer(RAW, "u1", N, at), at + N
    assert at == len(RAW)
    return out


C = columns()


def value(name, lat, lon):
    i = np.flatnonzero((C["row"] == int((90 - lat) * 10)) & (C["col"] == int((lon + 180) * 10)))
    assert len(i) == 1, "not settled"
    k = C[name][i[0]]
    return None if k == 255 else BY[name]["values"][k]


def test_file_and_description_fit_together():
    assert C["country"].max() < len(INFO["country_ids"]) and C["town"].max() < len(INFO["towns"])
    for c in INFO["criteria"]:
        x = [p[0] for p in c["curve"]]
        assert x == sorted(x) and all(0 <= p[1] <= 100 for p in c["curve"])
        # "at most" goes with falling points, "at least" with rising ones
        assert (c["curve"][0][1] < c["curve"][-1][1]) == (c["sense"] == "min"), c["id"]
        assert c["source"] and c["what"]
        if "countries" in c:
            assert len(c["countries"]) == len(INFO["country_ids"])
        else:
            assert c["values"] == sorted(c["values"]) and len(c["values"]) <= 255
            assert C[c["id"]][C[c["id"]] != 255].max() < len(c["values"])
    for p in INFO["profiles"].values():
        assert set(p["weights"]) <= set(BY) and all(1 <= w <= 5 for w in p["weights"].values())


@pytest.mark.parametrize("name, lat, lon, low, high", [
    ("flood", 52.35, 4.92, 80, 100),     # Amsterdam lies below the sea
    ("flood", 48.15, 9.6, 0, 40),        # Swabian Jura
    ("heat", 33.45, -112.05, 100, 200),  # Phoenix
    ("heat", 55.95, -3.2, 0, 1),         # Edinburgh
    ("cold", 55.75, 37.6, 40, 120),      # Moscow
    ("cold", 1.35, 103.85, 0, 0),        # Singapore
    ("quake", 35.65, 139.75, 1, 6),      # Tokyo
    ("quake", 52.5, 13.35, 0, .1),       # Berlin
    ("storm", 14.6, 121.0, 1.5, 6),      # Manila
    ("storm", 48.15, 11.55, 0, 0),       # Munich
    ("air", 28.6, 77.2, 60, 130),        # Delhi
    ("people", 35.65, 139.75, 10e6, 30e6),
    ("city", 54.45, 9.05, 60, 150),      # Husum to Hamburg
    ("port", 51.95, 4.15, 0, 20),        # Rotterdam
])
def test_known_places(name, lat, lon, low, high):
    assert low <= value(name, lat, lon) <= high


NODE = """
import * as L from "%s"; import fs from "fs"; import zlib from "zlib";
const info = JSON.parse(fs.readFileSync("static/locate/criteria.json")), raw = zlib.gunzipSync(fs.readFileSync("static/locate/squares.bin.gz"));
const D = L.open(info, raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)), w = info.profiles.live.weights;
const s = L.score(D, w), t = L.score(D, w, { flood: 40, air: 12 }, i => info.country_ids[D.country[i]] === "DEU"), o = L.order(s), b = L.best(D, s, 20, 60, o);
const bad = [...t.keys()].filter(i => t[i] >= 0 && (info.country_ids[D.country[i]] !== "DEU" || !(L.value(D, "flood", i) <= 40) || !(L.value(D, "air", i) <= 12))).length;
console.log(JSON.stringify({ some: [0, 1000, 200000, 362000].map(i => [i, s[i]]), bad, left: t.filter(x => x >= 0).length, best: b.map(i => [D.row[i], D.col[i], s[i]]), top: s[o[0]], same: L.score(D, Object.fromEntries(Object.entries(w).map(([k, v]) => [k, v * 2])))[1000] === s[1000],
  steady: [...L.steadiness(D, b.slice(0, 10), b, w).values()] }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_arithmetic_of_the_page():
    out = json.loads(subprocess.run(["node", "--input-type=module", "-e", NODE % (ROOT / "web/js/locate_score.js").as_uri()], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    weights = INFO["profiles"]["live"]["weights"]
    for i, seen in out["some"]:  # the same average, computed a second time in Python
        total = share = 0
        for k, w in weights.items():
            c = BY[k]
            v = c["countries"][C["country"][i]] if "countries" in c else None if C[k][i] == 255 else c["values"][C[k][i]]
            if v is None:
                continue
            f = (lambda x: np.log10(max(x, 1))) if c.get("log") else float
            total, share = total + w * np.interp(f(v), [f(p[0]) for p in c["curve"]], [p[1] for p in c["curve"]]), share + w
        assert seen == pytest.approx(total / share, abs=.01)
    assert out["bad"] == 0 and out["left"] > 100          # limits and area hold without exception
    assert out["best"][0][2] == out["top"] and out["same"]
    for a in range(20):
        for b in range(a):
            (r, c, _), (q, d, _) = out["best"][a], out["best"][b]
            assert np.hypot((r - q) * 11.12, (c - d) * 11.12 * np.cos(np.radians(90 - (r + q + 1) / 20))) >= 59.9
    assert all(0 <= x <= 1 for x in out["steady"]) and sum(out["steady"]) <= 10


def test_no_advice():
    words = ((ROOT / "web/js/locate.js").read_text() + json.dumps(INFO["criteria"])).lower()
    assert not any(x in words for x in ("you should buy", "should sell", "guaranteed", "will rise"))
