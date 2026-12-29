"""Post hoc natural lift test. Estimate on a past-only suffix, freeze mass, score later torques.

No manipulation. Nominal model residuals are not independent force labels.
"""
from pathlib import Path
import argparse
import numpy as np
from support_franka39 import Panda, GRID, enrich, read_raw, extract, diagnostic, table


def window(a, right, n=20):
    mask=np.zeros(len(GRID),bool)
    mask[right-n+1:right+1]=True
    return mask


def trigger(a, speed=.04, rise=.10):
    # A rule for this experiment, not a physical contact detector.
    z=a["p"][:,2]
    for i in range(40,len(z)):
        if a["grip"][i] >= .5 or z[i]-z[0] < rise:
            continue
        if np.sqrt(np.mean(a["v"][i-19:i+1]**2)) <= speed:
            return i
    return -1


def measure(model,a):
    out={}
    for name,seconds in (("low",3.5),("pre",4.),("liftoff",4.5),("rise",5.5),
                         ("top",7.6),("later",8.35),("lower",10.),("land",11.8),("open",13.5)):
        i=np.searchsorted(GRID,seconds)-1
        out[name]=extract(model,a,window(a,i))
    for s in (.02,.04,.08):
        i=trigger(a,s)
        if i>=0:
            out["gate"+str(round(100*s))]=extract(model,a,window(a,i))
    return out


def projection(h,b):
    return (h*b).sum(1)/(h*h).sum(1)


def evaluate(segments,mass):
    at=lambda name,k:np.array([x[name][k]for x in segments])
    # Do not silently drop a trial when applying a threshold.
    available=set.intersection(*(set(row) for row in segments))
    for name in sorted(available-{"later","lower","land","open"}):
        z=at(name,"pos")[:,2]
        times=at(name,"time")
        assert max(times)+.21<7.95
        for physics in ("static","dynamic"):
            h,r=("h","res") if physics=="static" else ("hd","rd")
            col,y=at(name,h),at(name,r)
            for group in np.unique(mass):
                test=mass==group
                train=~test
                # Stage-specific intercept on other payloads only.
                bias=np.mean(y[train]-col[train]*mass[train,None],axis=0)
                pred=projection(col[test],y[test]-bias)
                for after in ("later","lower","land","open"):
                    # Torque readback uses the actual trajectory. Only mass is frozen.
                    a,b=at(after,"hd"),at(after,"rd")
                    common=(b[train]-a[train]*mass[train,None]).mean(0)
                    def error(w):
                        return np.sqrt(np.mean((b[test]-common-a[test]*w[:,None])**2))
                    yield dict(source=name,physics=physics,held_g=int(round(1000*group)),n=test.sum(),
                               later=after,z_median=np.median(z[test]),time_mean=times[test].mean(),
                               mass_mae_g=1000*abs(pred-group).mean(),
                               force_proxy_mae_N=9.81*abs(pred-group).mean(),
                               background=np.sqrt(np.mean((b[test]-b[train].mean(0))**2)),
                               zero=error(np.zeros_like(pred)),nominal=error(mass[test]),
                               mean_mass=error(np.full_like(pred,mass[train].mean())),
                               estimate=error(pred))


def run(pub,xml,out):
    model=Panda(xml)
    raw=list(read_raw(pub))
    mass=np.array([m for m,_,_ in raw])
    a=[enrich(model,r)for _,r,_ in raw]
    segments=[measure(model,r)for r in a]
    for speed in (.02,.04,.08):
        idx=[trigger(d,speed) for d in a]
        print(speed,"detected",sum(i>=0 for i in idx),
              np.round(np.percentile([GRID[i]for i in idx if i>=0],[0,50,100]),3))
    out.mkdir(exist_ok=True,parents=True)
    rows=list(evaluate(segments,mass))
    table(out,"support_forward.csv",rows)
    names=list(segments[0])
    timeline=[]
    for name in names:
        w=[x[name]for x in segments if name in x]
        if len(w)!=len(mass):
            continue
        rng=np.random.default_rng(3982)
        draw=np.hstack([rng.choice(np.flatnonzero(mass==m),(2000,6)) for m in np.unique(mass)])
        row,_=diagnostic(w,mass,draw)
        timeline.append(dict(source=name,**row))
        r=[q for q in rows if q["source"]==name and q["later"]=="later" and q["physics"]=="static"]
        if r:
            print(name, np.round([np.mean([v[k] for v in r])for k in
                ("mass_mae_g","zero","nominal","mean_mass","estimate")],4))
    table(out,"support_events.csv",timeline)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pub","xml","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    assert __debug__
    run(a.pub,a.xml,a.out)
