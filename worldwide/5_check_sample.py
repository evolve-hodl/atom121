"""Step 5: a random sample to check the world numbers against images.

  python 5_check_sample.py             draws 400 squares of 500 m (fixed seed) into check_sample.csv
  python 5_check_sample.py estimate    computes the corrected world area once somebody has looked at the squares

Every place on Earth has a known chance of being drawn. That is what the hand-picked places in config/ and the visual test
set lack, so those can test a model but not a world total. Squares are drawn in five groups by how much change the map
shows around them, so that rare construction is seen often enough. Fill in seen_new_percent (share of the square that was
not built-up in 2018 to 2020 and is in 2023 to 2025) from images, without looking at map_new_percent.
The estimate is the map total plus the average error found in the sample, per group and weighted by area.
"""
import os
from pathlib import Path

BUILD = Path(os.environ.get("ATOM_WORLD_BUILD", Path(__file__).resolve().parent.parent / "data" / "world_build"))
BUILD.mkdir(parents=True, exist_ok=True)
os.chdir(BUILD)
import sys
import numpy as np, pandas as pd
CSV = Path(__file__).resolve().parent / "check_sample.csv"


def estimate(o: pd.DataFrame, map_total: float) -> tuple[float, float]:
    """Corrected area in km2 and its standard error. map_total: newly built area of the whole map in km2."""
    o = o[pd.to_numeric(o.seen_new_percent, errors="coerce").notna()]
    d = (o.seen_new_percent.astype(float) - o.map_new_percent) / 100
    g = d.groupby(o.stratum); area = STRATA.reindex(sorted(o.stratum.unique()))
    return map_total + float((area * g.mean()).sum()), float(np.sqrt((area ** 2 * g.var(ddof=1) / g.count()).sum()))


STRATA = pd.Series({1: 6747158., 2: 14256864., 3: 16672758., 4: 13800607., 5: 86521605.})  # km2 of land per group
MAP_TOTAL = 485628.  # km2 newly built-up in the map, gross

if __name__ == "__main__" and sys.argv[1:] == ["estimate"]:
    total, se = estimate(pd.read_csv(CSV), MAP_TOTAL)
    print(f"Newly built-up: {total:,.0f} km2, 95 % range {total - 1.96 * se:,.0f} to {total + 1.96 * se:,.0f}. The map says {MAP_TOTAL:,.0f}.")
    sys.exit()

import numpy as np,pandas as pd,glob,json,rasterio,os
from rasterio.windows import from_bounds
from pyproj import Transformer
from concurrent.futures import ThreadPoolExecutor
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4")
rng=np.random.default_rng(121); N=1800*3600; K={k:np.zeros(N) for k in("c_land","c_new","c_b1")}; CU=np.zeros(N,int)
for f in glob.glob("io/*.npz"):
    d=np.load(f)
    if len(d["ids"]):
        for k in K: K[k][d["cid"]]+=d[k]
        CU[d["cid"]]=d["cu"]
u=pd.read_csv("units2.csv",keep_default_na=False); ct=np.array([""]+list(u.continent)); a3=np.array([""]+list(u.a3))
UN=np.load("units.npy",mmap_mode="r")
i=np.nonzero(K["c_land"]>1)[0]; df=pd.DataFrame(dict(cell=i,land=K["c_land"][i],new=K["c_new"][i],built=K["c_b1"][i],continent=ct[CU[i]],country=a3[CU[i]])); df=df[df.country!="ATA"]
s=df.new/df.land; df["stratum"]=np.select([s>=.02,s>=.005,s>=.001,df.built>0],[1,2,3,4],5)
g=df.groupby("stratum")[["land","new","built"]].sum(); g["cells"]=df.groupby("stratum").size(); print(g.round(0))
n={1:90,2:110,3:100,4:70,5:30}; out=[]
for k,m in n.items():
    q=df[df.stratum==k].sort_values(["continent","country","cell"]); c=q.land.cumsum().values; pick=(rng.random()+np.arange(m))*c[-1]/m
    for j in np.searchsorted(c,pick):
        r=q.iloc[j]
        for _ in range(500):
            la=90-(r.cell//3600+rng.random())/10; lo=(r.cell%3600+rng.random())/10-180
            if UN[int((90-la)*100),int((lo+180)*100)]>0: break
        out.append(dict(stratum=k,lat=round(la,5),lon=round(lo,5),country=r.country,continent=r.continent,weight_km2=round(c[-1]/m,1)))
o=pd.DataFrame(out); o.insert(0,"id",[f"W{i+1:03}" for i in range(len(o))])
B="CDEFGHJKLMNPQRSTUVWX"
def read(t):
    z=int((t.lon+180)//6)+1; b=B[min(19,int((t.lat+80)//8))]; e=32600+z if t.lat>=0 else 32700+z; res=[]
    for y in range(2018,2026):
        try:
            with rasterio.open(f"/vsicurl/https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/{z:02}{b}_{y}.tif") as src:
                x,yy=Transformer.from_crs(4326,src.crs,always_xy=True).transform(t.lon,t.lat); res.append(src.read(1,window=from_bounds(x-250,yy-250,x+250,yy+250,src.transform).round_offsets().round_lengths(),boundless=True,fill_value=0)[:50,:50])
        except Exception as ex: return None
    a=np.stack(res)==7; return 100*((a[:3].sum(0)<=1)&(a[5:].sum(0)>=2)).mean(),100*(a[5:].sum(0)>=2).mean()
if __name__=="__main__":
    with ThreadPoolExecutor(32) as ex: v=list(ex.map(read,o.itertuples()))
    o["map_new_percent"]=[None if x is None else round(x[0],2) for x in v]; o["map_built_percent"]=[None if x is None else round(x[1],2) for x in v]
    for c in("seen_new_percent","seen_built_percent","sure","note"): o[c]=""
    o.to_csv(Path(__file__).resolve().parent/"check_sample.csv",index=False); print("unread",o.map_new_percent.isna().sum()); W=o.groupby("stratum").weight_km2.sum(); m=o.groupby("stratum").map_new_percent.agg(["mean","std","count"]); print(m)
    print("map total from the sample",(W*m["mean"]/100).sum().round(0),"SE if the map told nothing",np.sqrt(((W*m["std"]/100)**2/m["count"]).sum()).round(0)); print(o.continent.value_counts().to_dict())
