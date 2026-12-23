"""Step 1: countries and regions as a grid of 0.01 degrees and as shapes for the map.

Borders: Natural Earth (public domain). Crimea and Sevastopol are counted as Ukraine, as in the resolutions of the UN
General Assembly. Countries that Natural Earth splits into very small units (for example 232 in the UK) use its larger
regions. The coast is extended by about 6 km so that harbours and land reclaimed from the sea count.
"""
import os
from pathlib import Path

BUILD = Path(os.environ.get("ATOM_WORLD_BUILD", Path(__file__).resolve().parent.parent / "data" / "world_build"))
BUILD.mkdir(parents=True, exist_ok=True)
os.chdir(BUILD)

import json, subprocess, urllib.request
NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
for name in ("ne_10m_admin_0_countries", "ne_10m_admin_1_states_provinces", "ne_10m_populated_places_simple"):
    if not Path(name + ".geojson").exists():
        urllib.request.urlretrieve(NE + name + ".geojson", name + ".geojson")
if not Path("owid.csv").exists():
    urllib.request.urlretrieve("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv", "owid.csv")

import json,numpy as np,rasterio.features as rf,pandas as pd
from rasterio.transform import from_origin
from scipy import ndimage as nd
from shapely.geometry import shape
from concurrent.futures import ProcessPoolExecutor
A1=json.load(open("ne_10m_admin_1_states_provinces.geojson"))["features"]
A0={f["properties"]["ADM0_A3"]:f["properties"] for f in json.load(open("ne_10m_admin_0_countries.geojson"))["features"]}
MOVE={"RUS-283":"UKR","RUS-5482":"UKR"}
rows=[];geo=[]
for f in A1:
    p=f["properties"]; a3=p["adm0_a3"]
    if p["adm1_code"] in MOVE or p["name"] in("Crimea","Sevastopol"): a3="UKR"
    rows.append(dict(code=p["adm1_code"],name=p["name_en"] or p["name"],a3=a3,country=(A0.get(a3)or{}).get("NAME_EN",p["admin"]),continent=(A0.get(a3)or{}).get("CONTINENT"),sub=(A0.get(a3)or{}).get("SUBREGION"),lat=p["latitude"],lon=p["longitude"],iso2=(A0.get(a3)or{}).get("ISO_A2_EH"),type=p["type_en"],pop=(A0.get(a3)or{}).get("POP_EST")))
    geo.append(shape(f["geometry"]))
df=pd.DataFrame(rows); df.index+=1; df.to_csv("units.csv",index_label="id")
def band(b):
    top=90-b*10; m=.2
    t=from_origin(-180,top+m,.01,.01); H=1000+40
    lo,hi=top-10-m,top+m
    g=[(x,i+1) for i,x in enumerate(geo) if x.bounds[1]<hi and x.bounds[3]>lo]
    a=rf.rasterize(g,(H,36000),transform=t,dtype="int16") if g else np.zeros((H,36000),"int16")
    w=np.concatenate([a[:,-20:],a,a[:,:20]],1)
    d,(i,j)=nd.distance_transform_edt(w==0,return_indices=True)
    w=np.where(d<=6,w[i,j],0)[20:-20,20:-20]
    return b,w.astype("int16")
if __name__=="__main__":
    print(len(df),df.a3.nunique(),df[df.a3.isna()|df.country.isna()]); print(df[df.name.isin(["Crimea","Sevastopol"])]); print(set(df.a3)-set(A0))
    out=np.lib.format.open_memmap("units.npy","w+","int16",(18000,36000))
    with ProcessPoolExecutor(3) as ex:
        for b,w in ex.map(band,range(18)): out[b*1000:(b+1)*1000]=w
    out.flush(); print((out>0).mean())

    # Shapes for the map, simplified with mapshaper (npm install mapshaper)
    import json,pandas as pd
    u=pd.read_csv("units.csv",keep_default_na=False); d=json.load(open("ne_10m_admin_1_states_provinces.geojson"))
    for i,f in enumerate(d["features"]): f["properties"]={"id":i+1,"a3":u.a3[i],"name":u.name[i],"country":u.country[i]}
    json.dump(d,open("a1.geojson","w"))

    import json,pandas as pd
    MERGE={"AZE","ESP","FRA","GBR","ITA","LVA","MKD","MLT","PHL","SVN"}
    u=pd.read_csv("units.csv",keep_default_na=False); d=json.load(open("ne_10m_admin_1_states_provinces.geojson"))["features"]
    SHORT={"People's Republic of China":"China","United States of America":"United States","The Bahamas":"Bahamas","The Gambia":"Gambia","Turkish Republic of Northern Cyprus":"Northern Cyprus","Republic of the Congo":"Congo","Democratic Republic of the Congo":"DR Congo","Federated States of Micronesia":"Micronesia"}
    key=[];nm=[]
    for i,f in enumerate(d):
        a=u.a3[i]; r=f["properties"].get("region") or ""
        if a in MERGE and r: key.append(a+"-"+r); nm.append(r)
        else: key.append(a+"-"+u.code[i].split("-")[-1].strip("?")+("" if u.name[i] else "x")); nm.append(u.name[i] or "Minor islands")
    u["rid"]=key;u["rname"]=nm;u["country"]=u.country.replace(SHORT)
    ids={k:n for n,k in enumerate(dict.fromkeys(key),1)}; u["r"]=u.rid.map(ids)
    u.to_csv("units2.csv",index=False)
    g=json.load(open("a1.geojson"))
    for i,f in enumerate(g["features"]): f["properties"]={"r":int(u.r[i]),"a3":u.a3[i],"name":nm[i],"country":u.country[i]}
    json.dump(g,open("a1.geojson","w")); print(len(ids),u.groupby("a3").r.nunique().sort_values().tail(12).to_dict()); print(sorted(set(u.country))[:400:12])

    shaper = os.environ.get("MAPSHAPER", "mapshaper")
    subprocess.run([shaper, "a1.geojson", *"-dissolve r copy-fields=a3,name,country -simplify 5% weighted keep-shapes -clean -o regions.geojson precision=0.01 -dissolve a3 copy-fields=country -simplify 45% weighted keep-shapes -o countries.geojson precision=0.01".split()], check=True)
