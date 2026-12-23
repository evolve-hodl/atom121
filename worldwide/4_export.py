"""Step 4: writes static/world/, the files the app reads."""
import os
from pathlib import Path

BUILD = Path(os.environ.get("ATOM_WORLD_BUILD", Path(__file__).resolve().parent.parent / "data" / "world_build"))
BUILD.mkdir(parents=True, exist_ok=True)
os.chdir(BUILD)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np,pandas as pd,glob,json,os,shutil
from metrics import *
from shapely.geometry import shape
OUT=str(Path(__file__).resolve().parent.parent/"static"/"world"); shutil.rmtree(OUT,ignore_errors=True); os.makedirs(OUT+"/country")
have_g=len(glob.glob("glad/*.npz"))>=280; have_l=len(glob.glob("loss/*.npz"))>=280; print("history",have_g,"loss",have_l)
NC=len(CN)+1; cname={a:u.country[u.a3==a].iloc[0] for a in CN}
f_=lambda v,n=3: None if v is None or not np.isfinite(v) else float(f"{float(v):.{n}g}")
lst=lambda a,n=5: [f_(v,n) for v in a]
def levels(reg): con=group(reg,c_of,NC); wor=con.sum(0,keepdims=True); return {"r":reg,"c":con,"w":wor}
H=levels(load("io","hist",(4,8,12))); TR=levels(load("io","tran",(4,12,12)))
if have_g: HG=levels(load("glad","hist",(4,5,8)))
if have_l: HL=levels(load("loss","hist",(4,26)))
land=lambda k:H[k][:,:,-1].sum(1)[:,[2,4,5,7,8,9,11]].sum(1)
MIN={"built":{"r":40,"c":60},"crops":{"r":150,"c":300}}
M={}; LAND={k:land(k) for k in "rc"}
for th,k in(("built",7),("crops",5)):
    for lv in "rc":
        reg=H[lv][...,k]; a,d=annual(np.r_[H["w"][...,k],reg],MIN[th][lv]); w=d.iloc[0]; d=d.iloc[1:].reset_index(drop=True); a=a[1:]
        d["enough"]&=(np.arange(len(d))>0)&(d.level>LAND[lv]*.0002)&(d.pct.abs()<(15 if th=="crops" else 25))
        d["dev"]=d.pace-(M[th,"c"][1].attrs["common"] if lv=="r" and (th,"c") in M else np.nanmedian(d.pace[d.enough])); d.attrs["common"]=float(np.nanmedian(d.pace[d.enough]))
        d["sig"]=sure(d.pct/d.pct_se,d.enough.values); d["dsig"]=sure(d.dev/d.pace_se,d.enough.values,.1); M[th,lv]=(a,d)
        if lv=="c": M[th,"w"]=(H["w"][...,k].sum(1),w)
        print(th,lv,"enough",d.enough.sum(),"sig",d.sig.sum(),"dsig",d.dsig.sum(),"common",round(d.attrs["common"],2))
        if lv=="r":  # step needs only be known once
            pass
def forest(rep):
    a=rep.sum(1); area=a.sum(1); L=a[:,1:]; n=L[:,-3:].mean(1); b=L[:,14:22]; us=b.mean(1)
    with np.errstate(all="ignore"):
        sd=np.log(np.maximum(b,1e-6)).std(1,ddof=1); sd=np.sqrt((7*sd**2+7*np.nanmedian(sd[area>500])**2)/14); q=rep*4; srep=q[:,:,-3:].mean(2).std(1,ddof=1)/2
        se=np.sqrt(sd**2*(1/3+1/8)+(srep/n)**2*2)
        d=pd.DataFrame(dict(level=n,usual=us,area=area,pct=100*n/area,dev=100*(n/us-1),rate=n,rate_se=srep,pct_se=100*srep/area,latest=L[:,-1]))
    d["enough"]=(area>100)&(us>.3); z=np.log(n/us)/se; d["sig"]=d.enough; d["dsig"]=sure(z,d.enough.values,.1,14); d["z"]=z; return L,d
if have_l:
    for lv in "rcw":
        M["forest",lv]=forest(HL[lv])
    M["forest","r"][1].loc[0,["enough","sig","dsig"]]=False; print("forest w",M["forest","w"][1].iloc[0].to_dict())
have_n=len([y for y in LY if os.path.exists(f"ntl/{y}.npz")])==12
if have_n:
    raw=np.stack([group((lambda s:s.reshape(len(s),-1).sum(1))(np.load(f"ntl/{y}.npz")["sum"]),r_of,NR) for y in LY],-1); raw[0]=0
    raw*=100/raw.sum(0)[4:].mean(); LI=levels(raw)          # unit: percent of the light of the world
    lc=np.log(np.maximum(LI["c"][LI["c"][:,4:].mean(1)>1e-3][:,3:],1e-9)); steps=np.median(np.diff(lc,axis=1),axis=0); drift=100*steps[1:].std(ddof=1)/np.sqrt(7)
    t8=np.arange(8)-3.5; y8=lc[:,1:]-lc[:,1:].mean(1,keepdims=True); common=np.median(y8-(y8*t8).sum(1,keepdims=True)/42*t8,axis=0); print("light: common steps %",(100*steps).round(1),"drift",round(drift,2))
    LAT={"c":np.zeros(NC),"r":np.zeros(NR)}
    for f in json.load(open("countries.geojson"))["features"]:
        if f["geometry"] and f["properties"]["a3"] in CN: LAT["c"][CN.index(f["properties"]["a3"])+1]=shape(f["geometry"]).representative_point().y
    for f in json.load(open("regions.geojson"))["features"]:
        if f["geometry"]: LAT["r"][f["properties"]["r"]]=shape(f["geometry"]).representative_point().y
    LAT["c"][CN.index("RUS")+1]=0                          # most of its light is far south of its middle
    for lv in "cr":
        a=LI[lv]; d=light(a,common,drift); d.loc[0,"enough"]=False; d["enough"]&=(d.pct.abs()<40)&(LAT[lv]<60)   # aurora and snow light up the far north
        mid=float(np.nanmedian(d.pace[d.enough])) if lv=="c" else M["light","c"][1].attrs["common"]; d.attrs["common"]=mid; d["dev"]=d.pace-mid
        d["sig"]=sure(d.pct/d.pct_se,d.enough.values); d["dsig"]=sure(d.dev/d.pace_se,d.enough.values,.1); M["light",lv]=(a,d); print("light",lv,d.enough.sum(),d.sig.sum(),(d.sig&(d.rate<0)).sum(),d.dsig.sum())
    wd=light(np.r_[LI["w"],LI["c"]],common*0,drift).iloc[0]; M["light","w"]=(LI["w"],wd); print("light world",wd.to_dict())
TH=["built"]+(["light"] if have_n else [])+(["forest"] if have_l else [])+["crops"]
C5=[2000,2005,2010,2015,2020]
def rec(lv,i):
    o={}
    for th in TH:
        a,d=M[th,lv]; r=d.iloc[i] if lv!="w" else (d if isinstance(d,pd.Series) else d.iloc[0])
        q=dict(level=f_(r.level),rate=f_(r.rate),rate_se=f_(r.rate_se,2),pct=f_(r.pct),pct_se=f_(r.pct_se,2),ok=bool(r.enough))
        if th=="forest": q.update(usual=f_(r.usual),area=f_(r.area),dev=f_(r.dev),latest=f_(r.latest),dsig=bool(r.dsig),sig=bool(r.sig))
        else: q.update(before=f_(r.pct_before),now=f_(r.pct_now),pace_se=f_(r.pace_se,2)); q.update(dev=f_(r.dev),dsig=bool(r.dsig),sig=bool(r.sig)) if lv!="w" else q.update(dev=f_(r.pace),dsig=False,sig=bool(abs(r.pct)>T8*r.pct_se))
        if th=="light": q["total"]=f_(100*(a[i][-2:].mean()/a[i][4:6].mean()-1)) if a[i][4:6].min()>0 else None   # last two years against 2018 and 2019
        o[th]=q
    return o
def detail(lv,i):
    o={"series":{th:lst(M[th,lv][0][i]) for th in TH},"land":f_(land(lv)[i],4)}
    t=TR[lv][i].sum(0); new=t[:,7].copy(); new[7]=0; o["from"]=dict(crops=f_(new[5]),forest=f_(new[2]),grass=f_(new[11]),other=f_(new.sum()-new[[5,2,11]].sum()))
    if have_g: g=HG[lv][i].sum(0); o["history"]={"built":lst(g[:,7]),"crops":lst(g[:,5]),"forest":lst(g[:,2])}
    return o
# places: 0.1 degree cells
print("cells"); N=1800*3600; CB=np.zeros((N,8),"f4"); CU=np.zeros(N,"i4"); CNEW=np.zeros(N,"f4"); CL=np.zeros((N,2),"f4")
for f in glob.glob("io/*.npz"):
    d=np.load(f)
    if len(d["ids"]): c=d["cid"]; CB[c]+=d["c_built"]; CU[c]=d["cu"]; CNEW[c]+=d["c_new"]
if have_l:
    for f in glob.glob("loss/*.npz"):
        d=np.load(f)
        if len(d["ids"]): c=d["cid"]; CL[c,0]+=d["c_l1"]/3; CL[c,1]+=d["c_l2"]/3
cr=r_of[CU]; g1=(CB[:,2]+CB[:,3]-CB[:,0]-CB[:,1])/4; g2=(CB[:,6]+CB[:,7]-CB[:,4]-CB[:,5])/4; gr=np.where((g1>0)&(g2>0),np.minimum((g1+g2)/2,CNEW/5),0)
P=[(f["geometry"]["coordinates"],f["properties"]["name"]) for f in json.load(open("ne_10m_populated_places_simple.geojson"))["features"]]
PX=np.radians([p[0][:2] for p in P]); PN=[p[1] for p in P]
def near(lat,lon):
    a,b=np.radians(lat),np.radians(lon); d=6371*np.arccos(np.clip(np.sin(a)*np.sin(PX[:,1])+np.cos(a)*np.cos(PX[:,1])*np.cos(PX[:,0]-b),-1,1)); j=d.argmin()
    if d[j]<8: return PN[j]
    y=PX[j]; br=np.degrees(np.arctan2(np.sin(b-y[0])*np.cos(a),np.cos(y[1])*np.sin(a)-np.sin(y[1])*np.cos(a)*np.cos(b-y[0])))%360
    return f"{d[j]:.0f} km {['north','north-east','east','south-east','south','south-west','west','north-west'][int((br+22.5)//45)%8]} of {PN[j]}" if d[j]<250 else "Remote area"
def spots(val,mask,n,least):
    i=np.nonzero(mask&(val>least))[0]; i=i[np.argsort(-val[i])][:n*12]; out=[]
    for c in i:
        la,lo=90-(c//3600+.5)/10,(c%3600+.5)/10-180
        if all(abs(la-o[0])>.25 or abs(lo-o[1])*np.cos(np.radians(la))>.25 for o in out): out.append([round(la,2),round(lo,2),f_(val[c]),near(la,lo),int(cr[c])])
        if len(out)==n: break
    return out
order=np.argsort(cr,kind="stable"); 
cc=c_of[cr]
world=dict(years=dict(built=[2018,2025],forest=[2001,2025],crops=[2018,2025],light=[2014,2025],history=C5),themes=TH,world={**rec("w",0),**detail("w",0)},countries=[],regions=[],spots=dict(built=spots(gr,cr>0,40,.05),**(dict(forest=spots(CL[:,1],cr>0,40,.5)) if have_l else {})))
geo=json.load(open("countries.geojson"));reg=json.load(open("regions.geojson"))
def box(g):
    s=shape(g); ps=list(s.geoms) if s.geom_type=="MultiPolygon" else [s]; big=max(ps,key=lambda p:p.area); ps=[p for p in ps if p.area>.08*big.area and abs(p.centroid.x-big.centroid.x)<70]
    b=np.array([p.bounds for p in ps]); c=big.representative_point(); return [round(float(v),2) for v in(b[:,0].min(),b[:,1].min(),b[:,2].max(),b[:,3].max())],[round(c.y,2),round(c.x,2)]
B={f["properties"]["a3"]:box(f["geometry"]) for f in geo["features"] if f["geometry"]}; BR={f["properties"]["r"]:box(f["geometry"]) for f in reg["features"] if f["geometry"]}
LR=land("r");LC=land("c")
nreg=u.groupby("a3").r.nunique()
cem=pd.read_csv("owid.csv"); cem=cem[cem.iso_code.notna()&cem.cement_co2.notna()]
ISO={"KOS":"OWID_KOS","PSX":"PSE","SAH":"ESH","SDS":"SSD"}
for i,a in enumerate(CN,1):
    if a=="ATA" or LC[i]<=0 or a not in B: continue
    world["countries"].append(dict(id=a,name=cname[a],continent=u.continent[u.a3==a].iloc[0],land=f_(LC[i],4),box=B[a][0],at=B[a][1],regions=int(nreg[a]),**rec("c",i)))
    m=cc==i; q=dict(id=a,**detail("c",i),spots=dict(built=spots(gr,m,12,.02)))
    if have_l: q["spots"]["forest"]=spots(CL[:,1],m,10,.1)
    z=cem[cem.iso_code==ISO.get(a,a)]; z=z[z.year>=2000]
    if len(z) and z.cement_co2.max()>.05: q["cement"]=[[int(y),f_(v)] for y,v in zip(z.year,z.cement_co2)]
    q["regions"]={}
    for r in R.index[R.a3==a]:
        if LR[r]<=0: continue
        d=detail("r",r); mr=m&(cr==r); d["spots"]=dict(built=spots(gr,mr,5,.02),**(dict(forest=spots(CL[:,1],mr,5,.1)) if have_l else {})); q["regions"][int(r)]=d
    json.dump(q,open(f"{OUT}/country/{a}.json","w"),separators=(",",":"))
w=cem[cem.iso_code=="OWID_WRL"]
for r in R.index:
    if R.a3[r]=="ATA" or LR[r]<=0 or r not in BR: continue
    world["regions"].append(dict(id=int(r),name=R.rname[r],a3=R.a3[r],box=BR[r][0],at=BR[r][1],land=f_(LR[r],4),**rec("r",r)))
# How far do two independent sources agree? Landsat maps of 2015 and 2020 against Sentinel-2 maps of 2018 to 2021
b=M["built","c"][1]; world["check"]=dict(points=int(sum(np.load(f)["hist"].sum() for f in glob.glob("io/*.npz") if len(np.load(f)["ids"]))/8/.1024),step=f_(np.nanmedian(b.step[b.enough]),2),step_share=f_((b.step[b.enough]>0).mean(),2))
if have_g:
    g=HG["c"][:,:,:,7].sum(1); ok=b.enough.values&(g[:,3]>100); a=100*(g[ok,4]/g[ok,3]-1)/5
    from scipy.stats import spearmanr
    world["check"].update(countries=int(ok.sum()),agree=f_(spearmanr(a,b.pct_before[ok])[0],2),glad=f_(100*(g.sum(0)[4]/g.sum(0)[3]-1)/5,2),sentinel=f_(M["built","w"][1].pct_before,3)); print("check",world["check"])
if have_n:
    g={}
    for z in json.load(open("gdp.json"))[1]:
        if z["value"]: g.setdefault(z["countryiso3code"],{})[z["date"]]=z["value"]
    d=M["light","c"][1]; pair=[(d.pct[i],100*(np.log(q["2024"])-np.log(q["2018"]))/6) for i,a in enumerate(CN,1) for q in[g.get({"KOS":"XKX","SDS":"SSD","PSX":"PSE"}.get(a,a),{})] if d.enough[i] and "2018" in q and "2024" in q]
    from scipy.stats import spearmanr
    world["check"].update(light_gdp=f_(spearmanr(*zip(*pair))[0],2),light_countries=len(pair),light_drift=f_(T8*drift,2)); print(world["check"])
json.dump(world,open(OUT+"/world.json","w"),separators=(",",":"))
for n,g,k in(("countries",geo,"a3"),("regions",reg,"r")):
    g["features"]=[dict(type="Feature",properties={"id":f["properties"][k],"name":f["properties"].get("name") or f["properties"]["country"],"a3":f["properties"]["a3"]},geometry=f["geometry"]) for f in g["features"] if f["geometry"] and f["properties"]["a3"]!="ATA"]
    json.dump(g,open(f"{OUT}/{n}.geojson","w"),separators=(",",":"),ensure_ascii=False)
