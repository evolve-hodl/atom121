"""Rates with uncertainty from yearly areas.

Growth is the mean of two slopes, 2018 to 2021 and 2022 to 2025. The step between 2021 and 2022 is never used: the map
rises there in about three of four countries at once, which points to a new version of the map.
The noise of a region is the scatter of its years around both slopes. Four degrees of freedom are few, so it is averaged
with the noise that is usual for regions of that size. The four interleaved quarters of the sample points show how much
is due to sampling; the larger of both errors counts.
"""
import os
from pathlib import Path

BUILD = Path(os.environ.get("ATOM_WORLD_BUILD", Path(__file__).resolve().parent.parent / "data" / "world_build"))
BUILD.mkdir(parents=True, exist_ok=True)
os.chdir(BUILD)

import numpy as np,pandas as pd,glob,json
from scipy import stats
u=pd.read_csv("units2.csv",keep_default_na=False); NR=u.r.max()+1; r_of=np.r_[0,u.r.values]
R=u.drop_duplicates("r").set_index("r")
CN=sorted(set(u.a3)); c_of=np.zeros(NR,int); c_of[R.index]=[CN.index(a)+1 for a in R.a3]
def group(x,to,n): o=np.zeros((n,)+x.shape[1:]); np.add.at(o,to,x); return o
def load(folder,key,shape):
    o=np.zeros((4597,)+shape)
    for f in glob.glob(folder+"/*.npz"):
        d=np.load(f); i=d["ids"].astype(int)
        if len(i): o[i]+=d[key]
    return group(o,r_of,NR)      # region, replicate, ...
Y=np.arange(2018,2026); A_,B_=slice(0,4),slice(4,8); x=np.arange(4)-1.5
def slopes(a):               # a[...,8] -> slope before, slope now, residual variance (4 degrees of freedom)
    s=[(a[...,q]*x).sum(-1)/5 for q in(A_,B_)]; rs=[a[...,q]-a[...,q].mean(-1,keepdims=True)-k[...,None]*x for q,k in zip((A_,B_),s)]
    return s[0],s[1],(rs[0]**2+rs[1]**2).sum(-1)/4
T8=stats.t.ppf(.975,8)
def annual(rep,min_level):   # rep[n,4,8] km2 per replicate
    a=rep.sum(1); s1,s2,v=slopes(a); lev=a.mean(1); ok=lev>min_level
    k=np.polyfit(np.log(lev[ok]),np.log(np.maximum(v[ok],1e-9)),1); prior=np.exp(np.polyval(k,np.log(np.maximum(lev,1e-3))))*np.exp(.5)  # median of log chi2/4 is ~ -.36, mean -.54
    v=(v+prior)/2
    q1,q2,_=slopes(rep*4); rv=[q.std(1,ddof=1)**2/4 for q in(q1,q2)]
    v1,v2=np.maximum(v/5,rv[0]),np.maximum(v/5,rv[1]); l1,l2=a[:,A_].mean(1),a[:,B_].mean(1)
    with np.errstate(all="ignore"):
        d=pd.DataFrame(dict(level=a[:,6:].mean(1),rate=(s1+s2)/2,rate_se=np.sqrt(v1+v2)/2,before=s1,now=s2,now_se=np.sqrt(v2),pct=50*(s1/l1+s2/l2),pct_before=100*s1/l1,pct_now=100*s2/l2,pct_se=50*np.sqrt(v1/l1**2+v2/l2**2),pace=100*(s2/l2-s1/l1),pace_se=100*np.sqrt(v1/l1**2+v2/l2**2),enough=ok))
        step=(np.log(a[:,4]/a[:,3])-(np.diff(np.log(a),axis=1)[:,[0,1,2,4,5,6]]).mean(1))*100
    d["step"]=step
    return a,d
def sure(z,ok,q=.05,dof=8):         # Benjamini-Hochberg: at most 5 % of the coloured areas are expected to be chance
    p=np.where(ok,2*stats.t.sf(np.abs(np.nan_to_num(z)),dof),1.); o=np.argsort(p); m=ok.sum(); w=p[o]<=q*np.arange(1,len(p)+1)/max(m,1); n=np.nonzero(w)[0].max()+1 if w.any() else 0
    s=np.zeros(len(p),bool); s[o[:n]]=True; return s
LY=np.arange(2014,2026)
def light(a,common,drift):   # a[n,12] light per year, common[8] shared yearly movement 2018 to 2025 in log, drift in % a year
    """Growth of light, 2018 to 2025. The sensors make most countries brighter or darker in the same year. That shared
    movement is taken out before the scatter is measured, and what may remain of it in the trend widens the range."""
    b=a[:,4:]*np.exp(-common); t=np.arange(8)-3.5; lev=b.mean(1); s=(b*t).sum(1)/42; v=((b-lev[:,None]-s[:,None]*t)**2).sum(1)/6
    ok=lev>1e-3; k=np.polyfit(np.log(lev[ok]),np.log(np.maximum(v[ok],1e-15)),1); v=(v+np.exp(np.polyval(k,np.log(np.maximum(lev,1e-9))))*np.exp(.36))/2
    with np.errstate(all="ignore"):
        h=[(b[:,q]*x).sum(1)/5/b[:,q].mean(1)*100 for q in(A_,B_)]; e=100*np.sqrt(v/lev**2)
        d=pd.DataFrame(dict(level=a[:,-3:].mean(1),rate=s,pct=100*s/lev,pct_se=np.sqrt(e**2/42+drift**2),pct_before=h[0],pct_now=h[1],pace=h[1]-h[0],pace_se=e*np.sqrt(2/5),enough=ok&(lev>0)))
    d["rate_se"]=d.pct_se*lev/100; return d
