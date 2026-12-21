"""Audit the matched warm starts, anonymous predictions and reached-state forks."""
import argparse,json
import numpy as np
from p32_tables import RES,ROOT,sha,SEEDS,LOADS,receipt,put,compare,paired


def world(write=False):
    m,z=receipt("world")
    assert m["plan"]==sha(ROOT/"experiments/phase1/p32_protocol.md")
    assert m["loads"]=={"nominal":[32122101,1.],"heavy":[32122101,1.65],"shift":[32122102,1.65]}
    assert len(set(m["inputs"]))==24 and m["order"]==["prior","weight","joint"]
    y=z["errors"].astype(float);changes=z["moves"].astype(float)
    assert y.shape==(3,3,3,2048,8) and changes.shape==(3,3,2048,6)
    assert np.isfinite(y).all() and (y>=0).all() and np.isfinite(changes).all() and (changes>=0).all()
    models=m["models"];before=json.loads((RES/"p29_joint.json").read_text())["models"]
    assert len(set(r["sha"] for r in models))==len(models)==6
    fits=[]
    for seed in SEEDS:
        pair=[v for v in models if v["seed"]==seed]
        assert [r["mode"] for r in pair]==["weight","joint"]
        assert all(pair[0][k]==pair[1][k] for k in ("order","initial","source","train","steps","code"))
        init,=[r for r in before if r["cfg"]["seed"]==seed and r["cfg"]["mode"]=="vote_value"]
        assert pair[0]["initial"]==init["sha"]
        for r in pair:
            assert r["train"]==19122001 and r["steps"]==512 and r["source"]==init["cfg"]["inputs"]
            curve=np.array(r["curve"]);assert np.isfinite(curve).all()
            np.testing.assert_array_equal(curve[:,0],np.arange(64,513,64))
            assert (curve[:,5:].max()>0)==(r["mode"]=="joint")
            fits.append(dict(model=r["mode"],seed=seed,steps=r["steps"],seconds=r["seconds"],
                          loss=curve[:,1].mean(),blocked_drive=curve[:,3].mean(),blocked_mech=curve[:,4].mean(),
                          **dict(zip(["filter","log_speed","log_accel","log_kp","log_inertia","log_friction"],
                                     curve[:,5:].mean(0)))))
    rows=[];pairs=[];updates=[]
    for i,key in enumerate(LOADS+["matched"]):
        idx=[i] if i<3 else [0,1]
        v=y[idx].mean(0)
        for sid,s in enumerate(SEEDS):
            updates.append(dict(load=key,seed=s,**dict(zip(["filter","log_speed","log_accel","log_kp",
                       "log_inertia","log_friction"],changes[idx,sid].mean((0,1))))))
        for j,name in enumerate(m["order"]):
            for sid,s in enumerate(SEEDS+["mean"]):
                measured=v[j,sid] if sid<3 else v[j].mean(0)
                rows.append(dict(load=key,model=name,seed=s,parents=256,**dict(zip(m["fields"],measured.mean(0)))))
        for j,k in ((2,1),(2,0),(1,0)):
            for col,name in enumerate(m["fields"]):
                pairs.append(paired(key,m["order"][j],m["order"][k],name,v[j,:,:,col].mean(0),v[k,:,:,col].mean(0)))
    for k,vv in (("fit",fits),("world_summary",rows),("world_pairs",pairs),("moves",updates)):put(k,vv,write)


def fork(write=False):
    m,z=receipt("fork")
    assert m["names"]==["three","six","whole"] and m["seeds"]==SEEDS
    assert m["train"]==[30122105,30122106] and m["cal"]==30122107 and m["diagnosis"]==30122108
    assert m["policy"]==json.loads((RES/"p31_control.json").read_text())["fitted"]
    assert len(set(m["sources"]))==64 and len({v["sha"] for v in m["models"]})==9
    cuts=[]
    for j,r in enumerate(m["models"]):
        assert (r["seed"],r["name"])==(SEEDS[j//3],m["names"][j%3])
        assert r["steps"]==r["curve"][-1][0]==1024
        choice=min(r["cal"]["grid"],key=lambda c:c["risk"])
        assert all(r["cal"][k]==v for k,v in choice.items())
        cuts.append(dict(seed=r["seed"],model=r["name"],steps=1024,cal_states=4096,**choice))
    y=z["labels"].astype(float);p=z["picks"];a=z["base"];h=z["period"]
    assert y.shape==(4096,7,3) and p.shape==(3,3,4096) and a.shape==h.shape==(4096,)
    assert p.max()<7 and a.max()<7 and np.isfinite(y).all() and y.min()>=0
    assert np.isin(h,[17,20]).all() and ((z["step"].astype(int)+3)*h<=200).all()
    rows=[];pairs=[]
    for per in (17,20,0):
        ix=np.where(h==per)[0] if per else np.arange(len(h))
        ix=ix[np.argsort(z["parents"][ix],kind="stable")]
        np.testing.assert_array_equal(z["parents"][ix],np.repeat(np.arange(256),len(ix)//256))
        for col,metric in enumerate(m["names"]):
            base=y[ix,a[ix],col]
            best=y[ix,:,col].min(1)
            for j,name in enumerate(m["names"]):
                picks=p[:,j][:,ix];actual=y[ix,picks,col]
                d=actual-base
                rows.append(dict(period=per,metric=metric,model=name,parents=256,states=len(ix),
                    decisions=d.size,changes=int((picks!=a[ix]).sum()),rate=(picks!=a[ix]).mean(),
                    incumbent_regret=(base-best).mean(),regret=(actual-best).mean(),gap=d.mean(),
                    harm1=int((d>1).sum()),help1=int((d< -1).sum()),worst=d.max()))
                pairs.append(compare(str(per),name,"inc",metric,actual.mean(0).reshape(256,-1),base.reshape(256,-1)))
    for k,vv in (("cuts",cuts),("fork_summary",rows),("fork_pairs",pairs)):put(k,vv,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    a=p.parse_args();world(a.write);fork(a.write)
