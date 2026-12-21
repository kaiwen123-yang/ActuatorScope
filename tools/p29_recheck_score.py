"""Pre-specified extra simulation recheck, stratified by root and task with complete parents."""
import argparse
import numpy as np
from p29_prices_score import receipt,sha,ROOT,RES,put


def weights():
    rng=np.random.default_rng(290121)
    out=np.zeros((10000,1024),np.int16)
    for i in range(4):
        for t in range(4):
            ids=256*i+4*rng.integers(64,size=(10000,64))+t
            np.add.at(out,(np.arange(10000)[:,None],ids),1)
    assert (out.reshape(-1,4,64,4).sum(2)==64).all()
    return out.astype(float)/1024.


def score(write=False):
    m,z=receipt("recheck")
    assert m["source"]==sha(RES/"p29_joint.json") and len(set(m["inputs"]))==32
    assert m["protocol"]==sha(ROOT/"experiments/phase1/p29_recheck_plan.md")
    assert m["roots"]=={f"fresh{i}":29122104+i for i in range(1,5)}
    names=m["methods"]
    assert names==["grid","pairvote","vote_value","control","joint","vote","fixed_path",
                   "kp_only","inertia_only","friction_only"]
    x=z["metrics"].astype(float);dq=z["dq"].astype(float);p=z["picks"];c=z["actual"]
    assert x.shape==(4,10,2048,4) and p.shape==(4,3,10,2,2048) and p.max()<7
    assert dq.shape==(4,3,10,2048) and c.shape==(4,2048,7)
    for t in (x,dq,c):assert np.isfinite(t).all() and t.min()>=0
    np.testing.assert_allclose(x[...,0],dq.mean(1),atol=1.e-6,rtol=2.e-6)
    r=(c-c.min(2,keepdims=True))[np.arange(4)[:,None,None,None,None],np.arange(2048),p]
    out=[];seeds=[];rows=[];tail=[]
    data={}
    for j,name in enumerate(names):
        for view in (0,1):
            label=name+("_cost" if view else "_mean")
            data[label]=r[:,:,j,view].mean(1).reshape(1024,8)
        for col,metric in enumerate(("dq","q","iq","shaft")):data[name+"_"+metric]=x[:,j,:,col].reshape(1024,8)
        for k in range(5):
            selection=[k] if k<4 else [0,1,2,3]
            panel=f"fresh{k+1}" if k<4 else "all"
            v=x[selection,j]
            values=r[selection][:,:,j]
            q=v[...,1]
            out.append(dict(panel=panel,model=name,parents=len(selection)*256,dq=v[...,0].mean(),
                q=q.mean(),q95=np.quantile(q,.95),iq=v[...,2].mean(),shaft=v[...,3].mean(),
                mean=values[:,:,0].mean(),cost=values[:,:,1].mean(),
                changed=int((p[selection][:,:,j,0]!=p[selection][:,:,j,1]).sum())))
            for s,seed in enumerate(m["seeds"]):
                seeds.append(dict(panel=panel,model=name,seed=seed,dq=dq[selection,s,j].mean(),
                         mean=values[:,s,0].mean(),cost=values[:,s,1].mean()))
    tests=[("pairvote_cost","pairvote_mean"),("control_dq","vote_value_dq")]
    tests.extend((name+"_cost",name+"_mean") for name in names if name!="pairvote")
    for k in ("dq","q","iq","shaft","cost","mean"):
        tests.extend((a+"_"+k,b+"_"+k) for a,b in (("control","grid"),("control","pairvote"),
            ("control","vote"),("control","joint"),("joint","vote"),("vote_value","vote"),
            ("control","fixed_path"),("kp_only","fixed_path"),("inertia_only","fixed_path"),
            ("friction_only","fixed_path"),("vote_value","pairvote")))
        if k!="dq":tests.append(("control_"+k,"vote_value_"+k))
    diff=np.stack([(data[a]-data[b]).mean(1) for a,b in tests])
    draws=weights()@diff.T
    ci=np.quantile(draws,[.0125,.025,.975,.9875],axis=0)
    for i,(a,b) in enumerate(tests):
        delta=diff[i]
        byroot=delta.reshape(4,256).mean(1)
        leave=(delta.sum()-delta)/1023.
        rows.append(dict(model=a,reference=b,primary=int(i<2),parents=1024,
              difference=delta.mean(),lo=ci[1,i],hi=ci[2,i],adj_lo=ci[0,i],adj_hi=ci[3,i],
              improvement_pct=-100.*delta.mean()/max(data[b].mean(),1.e-12),better=int((delta< -1.e-8).sum()),
              worse=int((delta>1.e-8).sum()),leave_min=leave.min(),leave_max=leave.max(),
              same_direction=int((byroot<0.).all()),**{f"root{k+1}":v for k,v in enumerate(byroot)}))
        l=data[a].mean(1);v=data[b].mean(1)
        tail.append(dict(model=a,reference=b,parents=1024,tail52=np.sort(l)[-52:].mean(),
               ref_tail52=np.sort(v)[-52:].mean(),worst=l.max(),ref_worst=v.max(),increase=delta.max(),
               worst_root=int(delta.argmax()//256+1),worst_parent=int(delta.argmax()%256),
               harm1=int((delta>1.).sum()),help1=int((delta< -1.).sum())))
    for k,t in (("recheck_summary",out),("recheck_pairs",rows),("recheck_seeds",seeds),("recheck_tail",tail)):
        put(k,t,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
