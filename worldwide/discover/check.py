"""Step 12: how often are the finds right, and how many known projects are among them? Writes check.json for the page Reliability.

The first number comes from verdicts on areas drawn at random (random = 1 in verdicts.csv). Only those count that would stay in the list
without a look at the pictures, because this is what the number has to tell. For the second, known_projects.csv holds large projects and events
that were written down before the scan was finished, with the families of change that would count as a hit.
"""
import json

import numpy as np
import pandas as pd

import base
import choose

HIT = dict(built=("city", "site", "mine", "coast"), bare=("mine", "site", "city"), trees=("clearing", "forest"), water=("water",), waterloss=("dry", "coast"),
           farmland=("farm",), builtloss=("razed", "forest"), solar=("solar",))
# looked at by hand: near Long Thanh only the growth of a town is marked, not the airport. Lake Urmia is in the list, further than 4 km from the point
BY_HAND = {"Long Thanh airport, Vietnam": False, "Lake Urmia, Iran": True}
FOUND_FIRST = 42  # projects found with the first choice of areas, before this test led to the added rules in choose_areas.py


def near(A, p, km=4):
    dx = np.maximum(0, np.maximum(A.w - p.lon, p.lon - A.e)) * 111.3 * np.cos(np.radians(p.lat))
    dy = np.maximum(0, np.maximum(A.s - p.lat, p.lat - A.n)) * 110.6
    return A[np.hypot(dx, dy) <= km]


def found(F, p):
    kinds = {k for family in p.expect.split("|") for k in HIT[family]}
    return BY_HAND.get(p.name, bool(near(F, p).kind.isin(kinds).any()))


if __name__ == "__main__":
    A = pd.read_parquet("candidates.parquet")
    drawn = A[(choose.verdicts(A, column="random") == 1) & choose.safe(A)].verdict
    V = pd.read_csv(base.HERE / "verdicts.csv").verdict
    areas = pd.concat([pd.read_parquet(f, columns=list("wsen")) for f in ("areas.parquet", "solar.parquet")])
    projects = list(pd.read_csv(base.HERE / "known_projects.csv").itertuples(index=False))
    F = pd.read_parquet("finds.parquet")
    hits = [found(F, p) for p in projects]
    check = dict(
        looked=len(drawn), real=int(drawn.isin(choose.RIGHT - {"partly"}).sum()), kind=int((drawn == "yes").sum()), partly=int((drawn == "partly").sum()),
        viewed=len(V), kept=int(V.isin(choose.RIGHT).sum()),
        projects=len(projects), raw=sum(len(near(areas, p)) > 0 for p in projects), found=sum(hits), found_before=FOUND_FIRST)
    json.dump(check, open("check.json", "w"))
    print(check)
    print("not in the list:", "; ".join(p.name for p, hit in zip(projects, hits) if not hit))
