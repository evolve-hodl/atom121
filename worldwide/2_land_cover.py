"""Step 2: yearly land cover 2018 to 2025 per region and per 0.1 degree cell.

Source: Impact Observatory annual land cover, 10 m, CC BY 4.0, public bucket io-10m-annual-lulc. The files carry reduced
copies in which every 32nd pixel in both directions was kept unchanged. That is a regular sample with one point every
320 m: about 1.3 billion points of land, the same ones each year, at a small part of the download.
2017 is left out. Its reduced copy holds the most frequent class of each block instead of one pixel, which makes large
classes larger. Compared with 2018 that would look like change.
"""
import os
from pathlib import Path

BUILD = Path(os.environ.get("ATOM_WORLD_BUILD", Path(__file__).resolve().parent.parent / "data" / "world_build"))
BUILD.mkdir(parents=True, exist_ok=True)
os.chdir(BUILD)
import urllib.parse
os.makedirs("io", exist_ok=True)
import urllib.request,json,re,collections
def g(u): return urllib.request.urlopen(u,timeout=60).read().decode()
def gcs(p):
    out=[];tok=""
    while True:
        d=json.loads(g(f"https://storage.googleapis.com/storage/v1/b/earthenginepartners-hansen/o?maxResults=1000&prefix={p}&fields=items(name,size),nextPageToken"+(f"&pageToken={tok}" if tok else "")))
        out+=[(i["name"],int(i["size"])) for i in d.get("items",[])]; tok=d.get("nextPageToken")
        if not tok: return out
idx={}
for y in (2000,2005,2010,2015,2020): idx[f"lc{y}"]=[x for x in gcs(f"GLCLU2000-2020/v2/{y}/") if x[0].endswith("tif")]
for k in ("lossyear","treecover2000"): idx[k]=[x for x in gcs(f"GFC-2025-v1.13/Hansen_GFC-2025-v1.13_{k}") if x[0].endswith("tif")]
import urllib.parse
io=[];tok=None
while True:
    t=g("https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/?list-type=2&max-keys=1000"+(f"&continuation-token={urllib.parse.quote(tok,safe='')}" if tok else ""))
    io+=[(a,int(b)) for a,b in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>",t)]
    m=re.search(r"<NextContinuationToken>([^<]+)",t)
    if not m: break
    tok=m[1]
idx["io"]=io
json.dump(idx,open("idx.json","w"))
import rasterio,numpy as np,json,sys,os,time
from pyproj import Transformer
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="5",GDAL_HTTP_RETRY_DELAY="1",VSI_CACHE="FALSE")
Y=list(range(2018,2026)); U="/vsicurl/https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/%s_%d.tif"
UN=np.load("units.npy",mmap_mode="r"); BANDS="CDEFGHJKLMNPQRSTUVWX"; NU=4600
EX={"31V":(0,3),"32V":(3,12),"31X":(0,9),"33X":(9,21),"35X":(21,33),"37X":(33,42)}
def rd(a):
    for t in range(4):
        try:
            with rasterio.open(U%a,overview_level=4) as o: return o.read(1),o.transform,o.crs
        except Exception as e:
            err=e; time.sleep(1+t)
    raise err
def one(z):
    f=f"io/{z}.npz"
    if os.path.exists(f): return z,"have"
    with ThreadPoolExecutor(8) as ex: R=list(ex.map(rd,[(z,y) for y in Y]))
    if len({r[0].shape for r in R})>1 or len({tuple(r[1]) for r in R})>1: return z,"SHAPE"
    A=np.stack([r[0] for r in R]); T,crs=R[0][1],R[0][2]; h,w=A.shape[1:]
    n=int(z[:2]); b=BANDS.index(z[2]); lo,hi=EX.get(z,(n*6-186,n*6-180)); s=-80+8*b; e=s+(12 if z[2]=="X" else 8)
    tr=Transformer.from_crs(crs,4326,always_xy=True); x=T[2]+T[0]*(np.arange(w)+.5); y=T[5]+T[4]*(np.arange(h)+.5)
    lon,lat=tr.transform(*np.meshgrid(x,y)); k=.9996*(1+(x-5e5)**2/(2*6371e3**2)); ar=np.broadcast_to((abs(T[0]*T[4])/k**2/1e6).astype("f4"),(h,w))
    if n in(1,60): lon=np.where(lon>180,lon-360,np.where(lon<-180,lon+360,lon))
    ok=(lon>=lo)&(lon<hi)&(lat>=s)&(lat<e)&(A[0]>0)
    u=np.zeros((h,w),"i4"); u[ok]=UN[np.clip(((90-lat[ok])*100).astype(int),0,17999),np.clip(((lon[ok]+180)*100).astype(int),0,35999)]
    ok&=u>0
    if not ok.any(): np.savez(f,ids=np.zeros(0)); return z,"no land"
    rr,cc=np.nonzero(ok); A=A[:,rr,cc]; A=np.where(A>11,0,A); u=u[rr,cc]; ar=ar[rr,cc]; rep=(rr%2)*2+cc%2; cell=((90-lat[rr,cc])*10).astype(int)*3600+((lon[rr,cc]+180)*10).astype(int)
    ids,ui=np.unique(u,return_inverse=True); K=len(ids)
    hist=np.stack([np.bincount((ui*4+rep)*12+A[i],ar,K*48).reshape(K,4,12) for i in range(8)],2)
    # majority class of the first and the last three years, 0 when all three differ
    maj=lambda a,b,c: np.where((a==b)|(a==c),a,np.where(b==c,b,0))
    E_,L=maj(*A[:3]),maj(*A[5:]); tran=np.bincount(((ui*4+rep)*12+E_)*12+L,ar,K*576).reshape(K,4,12,12)
    B=A==7; new=(E_!=7)&(L==7)&(B[:3].sum(0)<=1); first=np.full(len(u),9)
    for i in range(7,-1,-1): first=np.where(B[i]&(B[i:].mean(0)>=.75),i,first)
    fy=np.bincount(ui[new]*10+first[new],ar[new],K*10).reshape(K,10)
    cid,ci=np.unique(cell,return_inverse=True); C=len(cid); s_=lambda m: np.bincount(ci,ar*m,C).astype("f4")
    big=np.zeros(C,"i4"); mu=np.bincount(ci,u,C)/np.bincount(ci,None,C)
    # unit of the cell: the most frequent one
    pr=np.bincount(ci.astype("i8")*K+ui,None,C*K).reshape(C,K) if C*K<3e8 else None; cu=ids[pr.argmax(1)]
    np.savez_compressed(f,ids=ids,hist=hist.astype("f4"),tran=tran.astype("f4"),fy=fy.astype("f4"),cid=cid,cu=cu,c_land=s_(1),c_new=s_(new),c_lost=s_((E_==7)&(L!=7)),c_b0=s_(E_==7),c_b1=s_(L==7),c_tl=s_((E_==2)&(L!=2)&(L>0)),c_tg=s_((L==2)&(E_!=2)&(E_>0)),c_cl=s_((E_==5)&(L!=5)&(L>0)),c_cg=s_((L==5)&(E_!=5)&(E_>0)),c_t0=s_(E_==2),c_c0=s_(E_==5),
        c_built=np.stack([s_(B[i]) for i in range(8)],1), c_treebuilt=s_(new&(E_==2)),c_cropbuilt=s_(new&(E_==5)))
    return z,"ok"
if __name__=="__main__":
    io=[a[:-4] for a,_ in json.load(open("idx.json"))["io"] if a.endswith(".tif")]
    have={y:{a.split("_")[0] for a in io if a.endswith(f"_{y}")} for y in Y}; Z=sorted(set.intersection(*have.values())); print(len(Z),"zones")
    t=time.time()
    with ProcessPoolExecutor(6) as ex:
        for i,(z,m) in enumerate(ex.map(one,Z)):
            if m not in("ok","have") or i%60==0: print(i,z,m,round(time.time()-t),flush=True)
