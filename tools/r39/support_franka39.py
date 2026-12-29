"""NAD Franka: diagnostic of transmitted payload vs file-level mass.

Use only the 30 development recordings. Dynamic balances are retrospective,
not observer inputs. Never feed file labels or the derived weight channels.
"""
import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from arm_stopping39 import rig, sha, ridge, table
from arm_public39 import records, evaluate

mj = rig.mj
ASSET = "96ad67da03710f17f798c9478fd9e9efdf24a3bf8359f05e456dd9fb158ea273"
GRID = np.arange(200, 13801, 20)/1000
WINDOWS = {"early":(.3,.9), "low":(2.5,3.5), "top":(7.,7.6), "return":(12.75,13.75)}


class Panda:
    def __init__(self, xml):
        assert sha(xml)==ASSET
        root=ET.parse(xml).getroot()
        for node in list(root):
            if node.tag not in ("compiler","option","default","worldbody"):
                root.remove(node)
        for par in root.iter():
            for node in list(par):
                if node.tag in ("geom","light","camera","site"):
                    par.remove(node)
        self.m=mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d=mj.MjData(self.m)
        assert self.m.nv==self.m.nq==9
        assert [self.m.joint(i).name for i in range(7)]==[f"joint{i}" for i in range(1,8)]
        self.hand=self.m.body("hand").id

    def read(self, q, width, off=.1, v=None):
        d,m=self.d,self.m
        d.qpos[:7]=q
        d.qpos[7:]=.04*width
        d.qvel[:]=0
        if v is not None:
            d.qvel[:7]=v
        mj.mj_forward(m,d)
        b=d.body("hand")
        p=b.xpos+b.xmat.reshape(3,3)@np.array([0.,0.,off])
        jac=np.zeros((3,m.nv))
        mj.mj_jac(m,d,jac,None,p,self.hand)
        M=np.empty((m.nv,m.nv))
        mj.mj_fullM(m,M,d.qM)
        return p, jac[:,:7], d.qfrc_bias[:7].copy(), M[:7,:7].copy()


def read_raw(pub):
    sums={a.split()[1]:a.split()[0] for a in (pub/"SHA256SUMS").read_text().splitlines()}
    fs=sorted((pub/"NAD/data/franka/lift_hold/train").glob("*.csv"))
    assert len(fs)==30
    for fn in fs:
        assert sha(fn)==sums[fn.relative_to(pub).as_posix()]
        with fn.open() as f:
            rows=list(csv.DictReader(f))
        val=lambda name: np.array([float(a[name]) for a in rows])
        arm=lambda name: np.stack([val(name+str(i)) for i in range(1,8)],1)
        label=int(fn.stem.split("_")[0])/1000
        # These columns are checked only. The CSV force is generated from weight.
        assert np.all(val("lifting")==1) and np.allclose(val("force_z"), -9.81*label)
        t=val("timestamp")
        assert (np.diff(t)>=0).all()
        z=val("gripper_width")
        idx=1+np.flatnonzero(np.diff(z))
        assert len(idx)==2 and np.allclose(z[np.r_[0,idx]],[1.,.3,1.])
        d=dict(t=t,q=arm("pos"),v=arm("vel"),tau=arm("tau"),theta=arm("motor_pos"),grip=z)
        yield label, d, t[idx]


def select(d, ts):
    ix=np.searchsorted(d["t"],ts,side="right")-1
    assert min(ix)>=0 and np.all(d["t"][ix]<=ts) and np.max(ts-d["t"][ix]) < .075
    return {k:x[ix] for k,x in d.items()}


def enrich(model, raw):
    a=select(raw, GRID)
    kin=[model.read(q,o,.1,v) for q,o,v in zip(a["q"],a["grip"],a["v"])]
    for j,k in enumerate(("p","jac","bias","mass_matrix")):
        a[k]=np.stack([x[j] for x in kin])
    return a


def masks(a):
    t=GRID
    between=lambda l,r:(t>=l-1.e-9)&(t<r-1.e-9)
    z=a["p"][:,2]
    z0=np.median(z[between(*WINDOWS["low"])])
    for name,interval in WINDOWS.items():
        yield name,between(*interval)
    yield "low_equal",between(2.7,3.3)
    # Offline sensitivity: select the quietest contiguous 400 ms, not an on-line cue.
    for name,l,r in (("quiet_low",2.3,3.9),("quiet_top",6.45,8.4),("quiet_return",12.65,13.8)):
        starts=np.flatnonzero(between(l,r-.38))
        ss=np.array([np.mean(a["v"][i:i+20]**2) for i in starts])
        m=np.zeros(len(t),bool)
        i=starts[np.argmin(ss)]
        m[i:i+20]=True
        yield name,m
    # Matching on relative height is post hoc. No future samples in B15 reproduction.
    for tag,l,r in (("up",3.5,7.),("down",8.,12.5)):
        for h in (.04,.16,.28):
            ix=np.flatnonzero(between(l,r))
            i=ix[np.argmin(abs(z[ix]-z0-h))]
            m=np.zeros(len(t),bool)
            m[i-3:i+4]=True
            yield tag+str(round(h*100)),m
    for tick in range(500,13400,250):
        yield f"t{tick:05d}",between(tick/1000-.18,tick/1000+.2)


def extract(model, a, mask, off=.1, index=None):
    ix=np.flatnonzero(mask) if index is None else index
    md=lambda k:np.median(a[k][ix],0)
    q=md("q")
    p,j,g,_=model.read(q,float(md("grip")),off)
    v=a["v"][ix]
    t=a["t"][ix]
    assert np.all(np.diff(t)>=0) and t[-1]>t[0]
    h=9.81*j[2]
    # Full finite-interval torque check, using velocity increments instead of
    # differentiating quantized position. For repeated rows, zero increments remain.
    mid=lambda x:(x[1:]+x[:-1])*.5
    dt=np.diff(t)
    avg=lambda x:np.average(mid(x),axis=0,weights=dt)
    impulse=lambda matrix,vel:np.einsum("ijk,ik->j",mid(matrix),np.diff(vel,axis=0))/(t[-1]-t[0])
    mat,jac=a["mass_matrix"][ix],a["jac"][ix]
    tau0=avg(a["bias"][ix])+impulse(mat,v)
    tip=np.einsum("ijk,ik->ij",jac,v)
    hd=9.81*avg(jac[:,2,:])+impulse(jac.transpose(0,2,1),tip)
    tau=md("tau")
    gap=np.median((a["theta"]-a["q"])[ix],0)
    return dict(q=q,pos=p,tau=tau,gap=gap,res=tau-g,h=h,
                rd=avg(a["tau"][ix])-tau0,hd=hd,
                grip=float(md("grip")),v=np.sqrt(np.mean(v*v)),
                time=np.mean(t),rows=len(ix),distinct=np.unique(a["q"][ix],axis=0).shape[0],
                spread=np.max(np.linalg.norm(a["p"][ix]-a["p"][ix[0]],axis=1)))


def slope(x, y):
    """Derivative wrt nominal kg. y has axes file x joint."""
    z=x-x.mean(0)
    return z@y/(z@z)


def diagnostic(rows,mass,draw):
    a={k:np.array([r[k]for r in rows])for k in rows[0]}
    h0=a["h"].mean(0)
    unit=h0@h0
    beta=slope(mass,a["res"])
    alpha=beta@h0/unit
    raw=slope(mass,a["tau"])
    dyn=a["hd"].mean(0)
    altd=slope(mass,a["rd"])@dyn/(dyn@dyn)
    # Stratified file bootstrap; no treatment of individual timestamps as trials.
    sub=a["res"][draw]
    gs=a["h"][draw].mean(1)
    x=mass[draw]-mass[draw].mean(1,keepdims=True)
    slopes=(x[...,None]*sub).sum(1)/(x*x).sum(1,keepdims=True)
    bounds=np.percentile((slopes*gs).sum(1)/(gs*gs).sum(1),[2.5,97.5])
    loo=[]
    for i in range(len(mass)):
        ix=np.arange(len(mass))!=i
        g=a["h"][ix].mean(0)
        loo.append(slope(mass[ix],a["res"][ix])@g/(g@g))
    ans=dict(t_med=np.median(a["time"]),z_med_m=np.median(a["pos"][:,2]),
             v_median_rms=np.median(a["v"]),tcp_span_median_mm=1e3*np.median(a["spread"]),
             grip_min=min(a["grip"]),grip_max=max(a["grip"]),
             distinct_med=np.median(a["distinct"]),rows_med=np.median(a["rows"]),
             geom_norm=np.sqrt(unit),slope_norm=np.linalg.norm(beta),
             alpha=alpha,alpha_raw=raw@h0/unit,alpha_dynamic=altd,
             lo=bounds[0],hi=bounds[1],loo_min=min(loo),loo_max=max(loo),
             orthogonal_fraction=np.linalg.norm(beta-alpha*h0)/np.sqrt(unit),
             cosine=beta@h0/np.sqrt(unit)/max(np.linalg.norm(beta),1.e-9))
    for i in range(7):
        ans.update({f"jac_g_{i+1}":h0[i],f"raw_slope_{i+1}":raw[i],f"res_slope_{i+1}":beta[i]})
    return ans,a

def mass_errors(a,y,test,method):
    train=~test
    if method=="mean":
        return np.full(test.sum(),y[train].mean())
    if method in ("static","dynamic"):
        res,h=(a["res"],a["h"])if method=="static"else (a["rd"],a["hd"])
        bias=np.mean(res[train]-h[train]*y[train,None],axis=0)
        return ((res[test]-bias)*h[test]).sum(1)/(h[test]**2).sum(1)
    if method=="proj":
        h=a["h"]
        X=((a["res"]*h).sum(1)/(h*h).sum(1))[:,None]
    elif method=="J2":
        X=a["tau"][:,1:2]
    elif method=="J4":
        X=a["tau"][:,3:4]
    elif method=="all":
        X=np.column_stack((a["q"],a["gap"],a["tau"]))
    else:
        X=a[method]
    return ridge(X[train],y[train],X[test])


def metrics(a,y,name):
    for method in ("mean","static","dynamic","proj","q","tau","gap","J2","J4","all"):
        for scheme in ("mass","repeat"):
            held=y if scheme=="mass" else np.arange(len(y))%6
            for group in np.unique(held):
                test=held==group
                pred=mass_errors(a,y,test,method)
                err=(pred-y[test])*1000
                yield dict(stage=name,method=method,fold=scheme,held=round(group*1000) if scheme=="mass" else int(group),
                           n=int(test.sum()),mae_g=np.mean(abs(err)),bias_g=np.mean(err),
                           rmse_g=np.sqrt(np.mean(err*err)),max_error_g=max(abs(err)))


def run(pub,xml,out):
    original,y,stats=records(pub)
    prior=Path(__file__).resolve().parents[2]/"experiments/r39/arm_franka_mass.csv"
    with prior.open() as f:
        old=list(csv.DictReader(f))
    new=list(evaluate(original,y))
    assert len(new)==len(old)==210
    for a,b in zip(new,old):
        assert int(b["held_g"])==a["held_g"] and b["inputs"]==a["inputs"] and b["windows"]==a["windows"]
        for k in ("mae_g","mean_hat_g","rms_g","max_abs_g"):
            np.testing.assert_allclose(a[k],float(b[k]),atol=1.e-8,rtol=1.e-11)
    print("210 earlier rows reproduced, repeated positions",stats[:,:2].sum(0))
    model=Panda(xml)
    raw=list(read_raw(pub))
    items=[enrich(model,k)for _,k,_ in raw]
    marker=np.array([c for _,_,c in raw])
    print("gripper transitions range",marker.min(0),marker.max(0))
    np.testing.assert_array_equal(y,np.array([v*1000 for v,_,_ in raw]))
    mass=y*.001
    rng=np.random.default_rng(3916)
    draw=np.hstack([rng.choice(np.flatnonzero(y==m),(2000,6)) for m in np.unique(y)])
    collections={}
    for i,a in enumerate(items):
        for name,mask in masks(a):
            collections.setdefault(name,[]).append(extract(model,a,mask))
            if name in WINDOWS:
                # Sensitivities change only nominal point or median weighting.
                for off in (0.,.2):
                    u=extract(model,a,mask,off)
                    collections.setdefault(f"{name}_z{off:.1f}",[]).append(u)
                ids=np.flatnonzero(mask)
                # Deduplicate joint position, retaining the first record in each run.
                take=ids[np.r_[True,(np.diff(a["q"][ids],axis=0)!=0).any(1)]]
                if len(take)<2:
                    take=ids[[0,-1]]
                collections.setdefault(name+"_dedup",[]).append(extract(model,a,mask,index=take))
    physical,score,groups=[],[],[]
    for name,batch in collections.items():
        row,d=diagnostic(batch,mass,draw)
        if name.endswith(("_z0.0","_z0.2")):
            row["alpha_dynamic"]="NA"
        physical.append(dict(stage=name,**row))
        if name in ("low","top"):
            idx=int(name=="top")
            np.testing.assert_allclose(d["tau"],original[:,idx,2],atol=1.e-10)
            np.testing.assert_allclose(d["q"],original[:,idx,0],atol=1.e-10)
            np.testing.assert_allclose(d["gap"],original[:,idx,1],atol=1.e-10)
        if not name.endswith(("_z0.0","_z0.2")):
            score.extend(metrics(d,mass,name))
        if not name.startswith("t0") and not name.startswith("t1"):
            for w in np.unique(y):
                j=y==w
                a=np.sum(d["h"]*d["res"],1)/np.sum(d["h"]**2,1)
                groups.append(dict(stage=name,mass_g=w,n=j.sum(),
                      z_mm=np.mean(d["pos"][j,2])*1000,
                      j2_mean=d["tau"][j,1].mean(),j2_std=d["tau"][j,1].std(),
                      j4_mean=d["tau"][j,3].mean(),j4_std=d["tau"][j,3].std(),
                      projected_g=np.mean(a[j])*1000,projected_std_g=np.std(a[j])*1000))
    table(out,"support_geometry.csv",physical)
    table(out,"support_mass.csv",score)
    table(out,"support_torque.csv",groups)
    print("counts",len(physical),len(score),len(groups))
    for k in physical:
        if k["stage"]in ("early","low","top","return","quiet_low","quiet_top","up16","down16"):
            print(k["stage"],*[round(k[j],5) for j in ("z_med_m","v_median_rms","geom_norm","alpha","lo","hi","alpha_dynamic","cosine")])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("public","xml","output"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("checks required")
    run(args.public,args.xml,args.output)
