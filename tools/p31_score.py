"""Recreate multi-objective comparisons; paired inference uses physical parents, never ticks."""
import argparse,json
import numpy as np
from p31_fork_score import receipt
from p31_tables import put
from p26_score import ROOT,RES,sha
from p21_score import compare

LOADS=["light","nominal","heavy","shift"]
NAMES=["track","iq_sat","base","risk","value","raw","one","blind","fixed","base20","risk20","short"]
FIELDS=["total","track","peak_iq","peak_shaft","saturation","max_error"]
SEEDS=[5101,5102,5103]


def paired(k,arm,ref,metric,x,y):
    return compare(k,arm,ref,metric,x.reshape(256,8),y.reshape(256,8))


def score(write=False):
    m,z=receipt("control");h,f=receipt("horizon")
    assert m["seeds"]==h["seeds"]==SEEDS and m["names"]==NAMES[:-1] and m["fields"][:6]==FIELDS
    assert m["loads"]==h["loads"]==LOADS and len(set(m["inputs"]))==32
    assert m["roots"]=={"light":[31122101,.65],"nominal":[31122101,1.],"heavy":[31122101,1.65],"shift":[31122102,1.65]}
    assert h["plan"]==sha(ROOT/"experiments/phase1/p31_horizon_plan.md")
    x=z["metrics"].astype(float)
    a=z["choices"];b=z["anchors"];inertia=z["inertia"]
    assert x.shape==(4,3,11,2048,9) and a.shape==b.shape==(4,3,11,2048,12)
    assert a.max()<7 and b.max()<7 and inertia.shape==(4,2048) and inertia.min()>0.
    for j,fac in enumerate((.65,1.,1.65)):np.testing.assert_allclose(inertia[j],inertia[1]*fac)
    for k,expected in ((6,(a!=b).sum(-1)),(7,(a[...,1:]!=a[...,:-1]).sum(-1)),(8,(a!=0).sum(-1))):
        np.testing.assert_array_equal(x[...,k],expected)
    assert (x[:,:,[2,9],:,6]==0.).all()
    assert (a[:,:,[3,4,5,6,7,8,10],:,9:]==b[:,:,[3,4,5,6,7,8,10],:,9:]).all()
    np.testing.assert_array_equal(a[:,:,2,:,0],a[:,:,9,:,0])
    np.testing.assert_array_equal(a[:,:,3,:,0],a[:,:,10,:,0])
    y=np.concatenate([x[...,:6],f["metrics"][:,:,None]],axis=2)
    p=np.concatenate([a,f["picks"][:,:,None]],axis=2)
    assert y.shape==(4,3,12,2048,6) and p.shape==(4,3,12,2048,12)
    assert p.max()<7 and np.isfinite(y).all() and y.min()>=0. and y[...,4].max()<=1.
    np.testing.assert_allclose(y[...,0],y[...,1]+2*y[...,2]+2*y[...,3]+10*y[...,4],rtol=3.e-6,atol=1.e-5)
    rows=[];pairs=[];trade=[];seeds=[];rates=[]
    for i,key in enumerate(LOADS+["matched"]):
        ix=[i] if i<4 else [0,1,2]
        v=y[ix].mean((0,1))
        for j,name in enumerate(NAMES):
            avg=v[j].mean(0)
            parent=v[j].reshape(256,8,6).mean(1)
            ref=9 if j in (9,10) else 2
            row=dict(load=key,model=name,parents=256,**dict(zip(FIELDS,avg)),
                    tail13=np.sort(parent[:,0])[-13:].mean(),worst=parent[:,0].max(),
                    peak95=np.quantile(v[j,:,2],.95),max_iq=y[ix][:,:,j,:,2].max(),
                    moved_fraction=(p[ix][:,:,j]!=p[ix][:,:,ref]).mean(),
                    override_rate=(x[ix][:,:,j,:,6].mean()/9. if j in (3,4,5,6,7,8,10) else ""))
            rows.append(row)
            for sid,s in enumerate(SEEDS):
                seeds.append(dict(load=key,model=name,seed=s,**dict(zip(FIELDS,y[ix][:,sid,j].mean((0,1))))))
            if j in (3,4,5,6,7,8,10):
                own=p[ix][:,:,j]!=b[ix][:,:,j]
                for window in range(3):
                    seg=own[:,:, :,window*3:window*3+3]
                    rates.append(dict(load=key,model=name,first_ms=window*51,
                            overrides=int(seg.sum()),decisions=seg.size,rate=seg.mean()))
        tests=[(3,k) for k in (0,1,2,4,5,6,7,8,11)]+[(2,0),(2,1),(6,2),(4,2),(11,2),(10,9),(10,3),(9,2)]
        for j,k in tests:
            for col,label in enumerate(FIELDS):
                pairs.append(paired(key,NAMES[j],NAMES[k],label,v[j,:,col],v[k,:,col]))
            d=(v[j]-v[k]).reshape(256,8,6).mean(1)
            trade.append(dict(load=key,model=NAMES[j],reference=NAMES[k],parents=256,
                help1=int((d[:,0]<-1.).sum()),harm1=int((d[:,0]>1.).sum()),worst_increase=d[:,0].max(),
                worst_parent=int(d[:,0].argmax()),peak_increase=d[:,2].max(),saturation_increase=d[:,4].max(),
                improved_all=int(((d[:,1]<0)&(d[:,2]<0)&(d[:,3]<0)).sum()),
                worse_all=int(((d[:,1]>0)&(d[:,2]>0)&(d[:,3]>0)).sum())))
    for j,k in ((0,1),(2,1)):
        for mode in (2,3):
            for col,name in enumerate(FIELDS):
                item=paired("load_contrast",LOADS[j]+"_"+NAMES[mode],"nominal_"+NAMES[mode],name,
                            y[j,:,mode,:,col].mean(0),y[k,:,mode,:,col].mean(0))
                pairs.append(item)
    for k,v in (("control_summary",rows),("control_pairs",pairs),("control_trade",trade),
                ("control_seeds",seeds),("override",rates)):put(k,v,write)
    _,old=receipt("forks")
    ix=np.arange(6144);cost=old["targets"][:,:,1]
    cost=cost-cost.min(1,keepdims=True)
    out=[]
    for j,k in enumerate(("physical51","physical17")):
        p0=f["forks"][j]
        assert p0.shape==(6144,) and p0.max()<7
        alt=cost[ix,p0]
        for col,name in ((0,"base"),(3,"risk")):
            base=cost[ix,old["picks"][:,col]].mean(0)
            v=compare("diagnosis",name,k,"regret",base.reshape(256,24),alt.reshape(256,24))
            out.append(dict(**v,base=base.mean(),short=alt.mean()))
    put("horizon_forks",out,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
