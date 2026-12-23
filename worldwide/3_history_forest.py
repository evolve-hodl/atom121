"""Step 3: land cover 2000 to 2020 (python 3_history_forest.py glad) and forest loss 2001 to 2025 (... loss).

Sources, both University of Maryland, Landsat, 30 m, CC BY 4.0:
  GLCLUC v2     land cover every five years      a point every 220 m is kept
  Global Forest Change v1.13                     a point every 110 m is kept, trees of at least 30 % cover in 2000
The files have no reduced copies, so each is streamed once (about 380 GB in total) and only the wanted lines are decoded.
Needs the list of files written by step 2.
"""
import os
from pathlib import Path

BUILD = Path(os.environ.get("ATOM_WORLD_BUILD", Path(__file__).resolve().parent.parent / "data" / "world_build"))
BUILD.mkdir(parents=True, exist_ok=True)
os.chdir(BUILD)
os.makedirs("glad", exist_ok=True); os.makedirs("loss", exist_ok=True)

import numpy as np,json,sys,os,time,urllib.request,imagecodecs,struct
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
UN=np.load("units.npy",mmap_mode="r"); B="https://storage.googleapis.com/earthenginepartners-hansen/"; Y=(2000,2005,2010,2015,2020)
def get(n):
    for t in range(5):
        try: return urllib.request.urlopen(B+n,timeout=120).read()
        except Exception as e: err=e; time.sleep(1+t)
    raise err
import tifffile,io
def rows(n,st):
    """Reads the file once from front to back and decodes only the wanted lines, so that memory stays small."""
    for t in range(6):
        try: return _rows(n,st)
        except Exception as e: err=e; time.sleep(1+2*t)
    raise err
def _rows(n,st):
    r=urllib.request.urlopen(B+n,timeout=60); total=int(r.headers["Content-Length"]); head=r.read(min(1200000,total)); p=tifffile.TiffFile(io.BytesIO(head)).pages[0]
    assert p.shape==(40000,40000) and p.predictor==1 and p.rowsperstrip==1 and p.compression in(1,5),(p.shape,p.predictor,p.rowsperstrip)
    o,c=p.dataoffsets,p.databytecounts; out=np.empty((40000//st,40000//st),"u1"); buf=head; base=0
    for i in sorted(range(40000//st),key=lambda i:o[i*st+st//2]):
        k=i*st+st//2; a,e=o[k],o[k]+c[k]
        while base+len(buf)<e:
            q=r.read(1<<20)
            if not q: raise IOError("short read")
            keep=buf[max(0,a-base):] if a<base+len(buf) else b""; base=base+len(buf)-len(keep); buf=keep+q
        if a<base: raise IOError("order")
        s=buf[a-base:e-base]; out[i]=np.frombuffer(imagecodecs.lzw_decode(s,out=40000) if p.compression==5 else s,"u1")[st//2::st]
    return out
CL=np.zeros(256,"u1")  # 1 bare/short veg 2 trees 3 wetland-short 4 water 5 crop 6 snow 7 built, 0 no data/ocean
CL[0:25]=1; CL[25:49]=2; CL[100:125]=3; CL[125:149]=2; CL[200:208]=4; CL[241]=6; CL[244]=5; CL[250]=7
def glad(t):
    f=f"glad/{t}.npz"
    if os.path.exists(f): return t,"have"
    (ur,uc),area,_,m=grid0(t,8); u=np.asarray(UN[ur][:,uc]).astype("i4")
    if not (u>0).any(): np.savez(f,ids=np.zeros(0)); return t,"no land"
    with ThreadPoolExecutor(5) as ex: A=np.stack([CL[a] for a in ex.map(lambda y:rows(f"GLCLU2000-2020/v2/{y}/{t}.tif",8),Y)])
    hist=np.zeros((4597,4,5,8)); tran=np.zeros((4597,4,8,8)); col=(np.arange(m)%2)
    for r in range(0,m,500):
        a=A[:,r:r+500]; rr,cc=np.nonzero((u[r:r+500]>0)&(a.max(0)>0))
        if not len(rr): continue
        a=a[:,rr,cc].astype("i4"); q=u[r:r+500][rr,cc]*4+((r+rr)%2)*2+col[cc]; ar=area[r+rr]
        for i in range(5): hist[:,:,i]+=np.bincount(q*8+a[i],ar,4597*32).reshape(4597,4,8)
        tran+=np.bincount((q*8+a[0])*8+a[4],ar,4597*256).reshape(4597,4,8,8)
    ids=np.nonzero(hist.sum((1,2,3)))[0]
    np.savez_compressed(f,ids=ids,hist=hist[ids].astype("f4"),tran=tran[ids].astype("f4")); return t,"ok"
def loss(t):
    f=f"loss/{t}.npz"
    if os.path.exists(f): return t,"have"
    u,area,cell,m=grid0(t,4)
    if not (UN[u[0]][:,u[1]]>0).any(): np.savez(f,ids=np.zeros(0)); return t,"no land"
    H="GFC-2025-v1.13/Hansen_GFC-2025-v1.13_%s_"+t+".tif"
    with ThreadPoolExecutor(2) as ex: L,T=ex.map(lambda k:rows(H%k,4),("lossyear","treecover2000"))
    hist=np.zeros((4597,4,26)); cells={}; col=(np.arange(m)%2)
    for r in range(0,m,500):   # in strips, a whole tile would need several GB
        uu=np.asarray(UN[u[0][r:r+500]][:,u[1]]); rr,cc=np.nonzero((uu>0)&(T[r:r+500]>=30))
        if not len(rr): continue
        q=uu[rr,cc].astype("i4"); l=L[r:r+500][rr,cc]; ar=area[r+rr]; hist+=np.bincount((q*4+((r+rr)%2)*2+col[cc])*26+l,ar,4597*104).reshape(4597,4,26)
        ci=(cell[0][r+rr]*3600+cell[1][cc]); w,j=np.unique(ci,return_inverse=True); z=np.stack([np.bincount(j,ar*k,len(w)) for k in(1,(l>=18)&(l<=20),(l>=23)&(l<=25),l>0)],1)
        for k,v in zip(w,z): cells[k]=cells.get(k,0)+v
    if not cells: np.savez(f,ids=np.zeros(0)); return t,"no trees"
    ids=np.nonzero(hist.sum((1,2)))[0]; cid=np.array(sorted(cells)); z=np.stack([cells[k] for k in cid]).astype("f4")
    np.savez_compressed(f,ids=ids,hist=hist[ids].astype("f4"),cid=cid,c_for=z[:,0],c_l1=z[:,1],c_l2=z[:,2],c_all=z[:,3]); return t,"ok"
def grid0(t,st):
    la=int(t[:2])*(1 if t[2]=="N" else -1); lo=int(t[4:7])*(1 if t[7]=="E" else -1); m=40000//st
    lat=la-(np.arange(m)*st+st//2+.5)*.00025; lon=lo+(np.arange(m)*st+st//2+.5)*.00025
    a,e2=6378.137,.00669438; ph=np.radians(lat); q=1-e2*np.sin(ph)**2
    return (np.clip(((90-lat)*100).astype(int),0,17999),np.clip(((lon+180)*100).astype(int),0,35999)),(np.radians(.00025*st)**2*a*a*(1-e2)*np.cos(ph)/q**2).astype("f4"),(((90-lat)*10).astype(int),((lon+180)*10).astype(int)),m
if __name__=="__main__":
    k=sys.argv[1]; d=json.load(open("idx.json"))
    sz={a.split("/")[-1][-12:-4]:s for a,s in d["lc2020" if k=="glad" else "treecover2000"]}
    if k=="loss": sz={t:s for t,s in sz.items() if t in {a[-12:-4] for a,_ in d["lossyear"]}}
    T=sorted(sz,key=lambda t:-sz[t]); 
    if len(sys.argv)>2: T=T[::int(sys.argv[2])][:3]
    t0=time.time()
    with ProcessPoolExecutor(3) as ex:
        for i,(t,m) in enumerate(ex.map({"glad":glad,"loss":loss}[k],T)):
            if m not in("ok","have","no land") or i%20==0: print(i,t,m,round(time.time()-t0),flush=True)
    print("done",round(time.time()-t0))
