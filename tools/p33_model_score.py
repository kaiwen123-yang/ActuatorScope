"""Paired changes of physical parameters, action errors, decisions, and whole task cost."""
import argparse,json
import numpy as np
from p33_tables import read,receipt,put,sha,RES,ROOT,paired,compare,SEEDS,LOADS

FIELDS=["total","tracking","current","shaft","saturation","max_error"]
MODES=["weight","joint","drive","mech","both"]
AXES=["filter","log_speed","log_accel","log_gain","log_inertia","log_friction"]


def audit(write=False):
    rows=[];summary=[]
    for key,n in (("gradient",256),("balance",1024)):
        m,z=receipt(key)
        ix=z["index"];e=z["error"];mag=z["magnitude"]
        assert m["steps"]==[1e-8,1e-4] and m["train"]==19122001
        assert len(np.unique(ix//8))==n and len(ix)==n
        if key=="gradient":assert ((ix//8)%4==0).all()
        else:
            np.testing.assert_array_equal(ix//8,np.arange(1024))
            assert (np.bincount(((ix//8)%32)*8+ix%8)==4).all()
        assert e.shape==(n,4,6,2,3) and np.isfinite(e).all() and e.min()>=0 and e.max()<=1.0000001
        assert np.isfinite(mag).all() and mag.min()>=0.
        wide=z["wide"];density=z["density"];corr=z["alignment"];act=z["activation"]
        np.testing.assert_array_equal(wide,density>0.)
        for tag,sel in (("all",np.ones((n,4),bool)),("speed",act[:,:,2]>0),
                        ("accel",act[:,:,3]>0),("both",(act[:,:,2]>0)&(act[:,:,3]>0))):
            if not sel.any():continue
            d=corr[sel]
            summary.append(dict(cohort=key,stratum=tag,parents=n,worlds=int(sel.sum()),
               drive_block=wide[sel][:,0].mean(),mech_block=wide[sel][:,1].mean(),
               drive_local=density[sel][:,0].mean(),mech_local=density[sel][:,1].mean(),
               cross50=np.median(d[:,0,0]),cross95=np.quantile(d[:,0,0],.95),action_cross50=np.median(d[:,1,0]),
               action_cross95=np.quantile(d[:,1,0],.95),speed_accel50=np.median(d[:,0,1]),
               active3=(d[:,0,2]==3).mean()))
        for col,axis in enumerate(AXES):
            for j,eps in enumerate(m["steps"]):
                for tag,q in (("all",np.ones((n,4),bool)),("triggered",wide[:,:,col//3])):
                    if not q.any():continue
                    for k,method in enumerate(("raw","block","local")):
                        v=e[:,:,col,j,k][q]
                        rows.append(dict(cohort=key,parameter=axis,eps=eps,stratum=tag,method=method,
                          count=len(v),mean=v.mean(),p50=np.median(v),p95=np.quantile(v,.95),above10=(v>.1).mean()))
    put("gradient",rows,write);put("coupling",summary,write)


def models(write=False):
    m,z=receipt("models")
    assert m["names"]==MODES and m["seeds"]==SEEDS and m["period"]==20 and len(set(m["inputs"]))==24
    assert m["loads"]=={"nominal":[33122101,1.],"heavy":[33122101,1.65],"shift":[33122102,1.65]}
    assert m["previous"]==sha(RES/"p32_world.json") and m["plan"]==sha(ROOT/"experiments/phase1/p33_protocol.md")
    assert len(m["models"])==len({r["sha"] for r in m["models"]})==9
    before=json.loads((RES/"p32_world.json").read_text())["models"]
    fits=[]
    for r in m["models"]:
        ref,=[x for x in before if x["mode"]=="weight" and x["seed"]==r["seed"]]
        assert all(ref[k]==r[k] for k in ("source","order","train","steps","initial"))
        v=np.array(r["curve"]);assert v.shape==(8,15) and np.isfinite(v).all()
        np.testing.assert_array_equal(v[:,0],np.arange(64,513,64))
        assert bool(v[:,9:12].max()>0)==(r["mode"]!="mech") and bool(v[:,12:].max()>0)==(r["mode"]!="drive")
        avg=v.mean(0)
        fits.append(dict(model=r["mode"],seed=r["seed"],seconds=r["seconds"],steps=r["steps"],loss=avg[1],
            drive_trigger=avg[3],drive_scaled=avg[4],mech_trigger=avg[6],mech_scaled=avg[7],**dict(zip(AXES,avg[9:]))))
    e=z["errors"];x=z["metrics"].astype(float);a=z["choices"];motion=z["action"].astype(float)
    assert x.shape==(3,5,3,2048,6) and a.shape==(3,5,3,2048,10) and a.max()<7 and a.min()>=0
    assert e.shape==(3,5,3,256,11) and np.isfinite(e).all() and e.min()>=0
    assert np.isfinite(x).all() and x.min()>=0 and x[...,4].max()<=1
    np.testing.assert_array_equal(motion.reshape(3,5,3,256,8).mean(-1),e[...,0])
    np.testing.assert_allclose(x[...,0],x[...,1]+2*x[...,2]+2*x[...,3]+10*x[...,4],atol=1e-5,rtol=3.e-6)
    assert (z["src"]<np.arange(10)*20).all()
    rows=[];pairs=[];decisions=[]
    for idx,key in enumerate(LOADS+["matched"]):
        ix=[idx] if idx<3 else [0,1]
        v=x[ix].mean(0).reshape(5,3,256,8,6).mean(3)
        t=e[ix].mean(0)
        data=np.concatenate([v,t],3);means=data.mean(1)
        names=FIELDS+m["fields"]
        tail=[]
        for i,mode in enumerate(MODES):
            for sid,seed in enumerate(SEEDS+["mean"]):
                p=data[i,sid] if sid<3 else means[i]
                tail13=np.sort(p[:,0])[-13:].mean()
                if sid==3:tail.append(tail13)
                rows.append(dict(load=key,model=mode,seed=seed,parents=256,**dict(zip(names,p.mean(0))),
                                tail13=tail13,worst=p[:,0].max()))
        for j,k in ((1,0),(2,0),(3,0),(4,0),(4,1),(4,2),(4,3)):
            for col,name in enumerate(names):
                r=compare(key,MODES[j],MODES[k],name,means[j,:,col],means[k,:,col])
                pairs.append(r)
                if not col:cost=r
            d=means[j]-means[k]
            sd=(v[j,:,:,0]-v[k,:,:,0]).mean(1)
            changed=a[ix,j]!=a[ix,k]
            decisions.append(dict(load=key,model=MODES[j],reference=MODES[k],delta=d[:,0].mean(),lo=cost["lo"],hi=cost["hi"],
                seed5101=sd[0],seed5102=sd[1],seed5103=sd[2],tail_delta=tail[j]-tail[k],
                improved_action=int((d[:,6]<0).sum()),better_prediction_worse_cost=int(((d[:,6]<0)&(d[:,0]>0)).sum()),
                same_decisions=int((~changed.any(-1)).sum()),episodes=changed[...,0].size,different_tick=changed.mean(),
                harmed1=int((d[:,0]>1.).sum()),worst_increase=d[:,0].max(),worst_parent=int(d[:,0].argmax()),
                passed=int(cost["hi"]<0 and sd.max()<0 and tail[j]<=tail[k]) if (j,k)==(4,0) and key in ("matched","shift") else ""))
    for tag,s in (("fit",fits),("model_summary",rows),("model_pairs",pairs),("model_effect",decisions)):put(tag,s,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    a=p.parse_args();audit(a.write);models(a.write)
