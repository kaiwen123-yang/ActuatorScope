"""Paired closed-loop scores. Never count a matched load, tick or seed as another parent."""
import argparse
import numpy as np
from p32_tables import RES,ROOT,SEEDS,LOADS,sha,receipt,put,paired

NAMES=["prior","weight","joint","inc","three","six","whole","repeat","weight_whole","joint_whole"]
SHORT=[1,2,3,6,8,9]
FIELDS=["total","track","peak_iq","peak_shaft","saturation","max_error"]
TRIALS=["due17","due20","swap","historical","measured20"]
TESTS=[(2,1),(2,0),(1,0),(3,0),(4,3),(5,3),(6,3),(7,6),(6,4),(6,5),(9,8),(8,1),(9,2),(9,6)]


def collect(key,original):
    m,z=receipt(key)
    assert m["seeds"]==SEEDS
    h=m["period"];n=199//h+1
    assert h in (17,20) and (key in ("due20","measured20"))==(h==20)
    mask=z["late"];assert mask.shape==(72,n) and np.isin(mask,[0,1]).all()
    held=mask[np.arange(2048)%72].astype(bool)
    if key.startswith("due"):
        assert m["names"]==NAMES and m["trial"]=="due" and m["loads"]==LOADS and m["fields"]==FIELDS
        for k in ("world","fork"):assert m["inputs"][k]==sha(RES/f"p32_{k}.json")
        assert not held.any()
        y=z["metrics"].astype(float);a=z["choices"];anchor=z["anchors"]
        assert y.shape==(3,3,10,2048,6) and a.shape==anchor.shape==(3,3,10,2048,n)
        assert anchor.min()>=0 and anchor.max()<7 and (a[:,:,:4]==anchor[:,:,:4]).all()
        change=a!=anchor
        assert change[:,:,[4,5,6,8,9]].sum(-1).max()<=1
        assert not change[...,np.arange(n)*h+3*h>200].any()
        assert (z["source"]<np.arange(n)*h).all() and z["source"].min()>=-1
        assert (np.diff(z["source"],axis=-1)>=0).all()
        for i in (4,5,6,7):
            mark=change[:,:,i]
            same=mark.cumsum(-1)-mark==0
            assert (anchor[:,:,i][same]==a[:,:,3][same]).all()
        return NAMES,y,a,change.sum(-1),held
    assert m["plan"]==sha(ROOT/"experiments/phase1/p32_extra_plan.md")
    assert m["trial"]==key and all(sha(RES/(k+".json"))==v for k,v in m["sources"].items())
    _,ref,ids,changed,_=original
    sub=z["index"]
    if key=="swap":
        assert (sub==np.arange(2048)).all() and m["checks"]==0 and not held.any()
        assert m["names"]==["weight_with_joint_physics","joint_with_fixed_physics"]
        assert m["solved"]==36864
        def joined(a,b):return np.concatenate([a[:,:,1:3],b],axis=2)
        return ["weight","joint","physical_only","posterior_only"],joined(ref,z["metrics"]),joined(ids,z["choices"]),joined(changed,z["changes"]),held
    if key=="historical":
        with np.load(RES/"p31_post.npz",allow_pickle=False) as t:np.testing.assert_array_equal(t["timing"][:,:,2]>17,mask)
    else:
        _,t=receipt("timing")
        assert not (t["paced17"][1,:,:,2]>17).any()
        np.testing.assert_array_equal(t["paced20"][1,:,:,2]>20,mask)
    np.testing.assert_array_equal(sub,np.flatnonzero(held.any(1)))
    names=[NAMES[j] for j in SHORT]
    assert m["names"]==names and m["checks"]==432 and m["solved"]==432+54*len(sub)
    out=[]
    for data,k in ((ref,"metrics"),(ids,"choices"),(changed,"changes")):
        row=data[:,:,SHORT].copy()
        row[:,:,:,sub]=z[k]
        out.append(row)
    before=np.cumsum(held,axis=-1)==0
    np.testing.assert_array_equal(out[1][:,:,:,before],ids[:,:,SHORT][:,:,:,before])
    return names,*out,held


def check_values(y,a,counts,held):
    assert np.isfinite(y).all() and y.min()>=0 and y[...,4].max()<=1
    assert a.max()<=7 and a.min()>=0 and ((a==7)==held).all()
    assert counts.min()>=0 and counts.max()<=9
    np.testing.assert_allclose(y[...,0],y[...,1]+2*y[...,2]+2*y[...,3]+10*y[...,4],rtol=3.e-6,atol=1.e-5)


def summarize(write=False):
    summary=[];pairs=[];seeds=[];trade=[];gates=[];baseline={}
    for key in TRIALS:
        ref="due20" if key=="measured20" else "due17"
        names,y,a,change,held=collect(key,baseline.get(ref))
        check_values(y,a,change,held)
        if key.startswith("due"):baseline[key]=(names,y,a,change,held)
        for pos,group in enumerate(LOADS+["matched"]):
            ix=[pos] if pos<3 else [0,1]
            data=y[ix].mean(0);means=data.mean(0)
            tail=[]
            for j,name in enumerate(names):
                unit=means[j].reshape(256,8,6).mean(1)
                tail.append(np.sort(unit[:,0])[-13:].mean())
                summary.append(dict(trial=key,load=group,model=name,parents=256,
                     **dict(zip(FIELDS,unit.mean(0))),tail13=tail[j],worst=unit[:,0].max(),
                     episodes=int(np.prod(change[ix][:,:,j].shape)),changed=int((change[ix][:,:,j]>0).sum()),
                     changes=int(change[ix][:,:,j].sum()),held=int(held.sum()),slots=held.size))
                for sid,s in enumerate(SEEDS):
                    seeds.append(dict(trial=key,load=group,model=name,seed=s,
                                **dict(zip(FIELDS,data[sid,j].mean(0)))))
            def compare(op,model,reference,u,v,moved=""):
                rows=[]
                for k,f in enumerate(FIELDS):
                    row=dict(trial=key,kind=op,**paired(group,model,reference,f,u[:,k],v[:,k]))
                    pairs.append(row);rows.append(row)
                delta=(u-v).reshape(256,8,6).mean(1)
                trade.append(dict(trial=key,kind=op,load=group,model=model,reference=reference,
                        moved=moved,help1=int((delta[:,0]<-1).sum()),harm1=int((delta[:,0]>1).sum()),
                        worst_parent=int(delta[:,0].argmax()),worst_increase=delta[:,0].max(),
                        worse_all=int((delta[:,1:4]>0).all(1).sum()),peak_increase=delta[:,2].max()))
                return rows[0]
            if key=="swap":
                tests=[(2,0),(3,0),(1,2),(1,3)]
                compare("interaction","joint_minus_physical","posterior_minus_weight",means[1]-means[2],means[3]-means[0])
                # Percentages for a contrast of differences have no physical reference.
                for row in pairs[-6:]:row["improvement_pct"]=""
            elif key.startswith("due"):tests=TESTS
            else:tests=[(1,0),(3,2),(5,4)]
            for j,k in tests:
                change_rate=(a[ix][:,:,j]!=a[ix][:,:,k]).mean()
                r=compare("within",names[j],names[k],means[j],means[k],change_rate)
                if key=="due17" and group in ("matched","shift") and (j,k) in ((2,1),(6,3)):
                    d=(data[:,j,:,0]-data[:,k,:,0]).mean(1)
                    gates.append(dict(load=group,model=names[j],reference=names[k],gap=r["difference"],
                        upper95=r["hi"],seed5101=d[0],seed5102=d[1],seed5103=d[2],
                        tail_delta=tail[j]-tail[k],passed=int(r["hi"]<0 and d.max()<0 and tail[j]<=tail[k])))
            if key in ("due20","historical","measured20"):
                for j,name in enumerate(names):
                    old=baseline[ref][1][ix][:,:,NAMES.index(name)].mean((0,1))
                    compare("period" if key=="due20" else "drop",name,ref+"_"+name,means[j],old)
    assert len(gates)==4
    for k,v in (("summary",summary),("pairs",pairs),("seeds",seeds),("trade",trade),("gates",gates)):put(k,v,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    summarize(p.parse_args().write)
