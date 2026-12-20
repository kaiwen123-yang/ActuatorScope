"""Rebuild shared-recognizer order comparisons. Four parameter settings per parent."""
import argparse,json
import numpy as np
from p21_score import compare
from p26_score import ROOT,RES,sha
from p27_cross_score import put


def score(write=False):
    f=RES/"p27_order.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert sha(f)==m["sha"] and m["code"]==sha(ROOT/"tools/p27_order_fit.py")
    tag=m["design"]
    assert tag["test"]==27122104 and tag["train"]==19122001 and not m["hardware"]
    for k,file in [("order","order"),("recipe","excitation"),("recognition","recognize")]:
        assert tag[k]==sha(ROOT/"tools"/f"p27_{file}.py")
    assert m["methods"]==["plain","events","responses","independent","paired","shift_events"]
    assert m["waves"]==["SSRR","RRSS","SRSR","RSRS"] and m["seeds"]==[5101,5102,5103]
    assert len({r["sha"] for r in m["models"]})==15
    assert {(r["mode"],r["seed"]) for r in m["models"] if r["trace"][-1][0]==768}=={
        (k,s) for k in m["methods"][:5] for s in m["seeds"]}
    with np.load(f,allow_pickle=False) as z:
        x=z["scores"].astype(float);v=z["flags"].astype(float)
        assert x.shape==(6,3,4,1024,18) and np.isfinite(x).all() and x.min()>=-1.e-7
        assert v.shape==(1024,4,2) and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
        for k in ("energy","travel"):
            a=z[k]
            assert a.shape==(1024,4) and a.min()>0 and np.allclose(a,a[0,0],atol=1.e-10,rtol=1.e-10)
        energy=z["energy"].mean();travel=z["travel"].mean()
    assert np.isin(x[...,[5,6,7,8,9,10,11,12,13,16]],[0.,1.]).all()
    np.testing.assert_array_equal(x[...,11],np.maximum(x[...,9],x[...,10]))
    q=x.mean(1)
    rows=[];pairs=[];seeds=[]
    def compare_models(panel,key,ref,a,b):
        for j in (0,1,2,3,4,9,10,11,16,17):
            pairs.append(compare(panel,key,ref,m["fields"][j],a[:,j].reshape(256,4),b[:,j].reshape(256,4)))
    for i,w in enumerate(m["waves"]+["all"]):
        y=q[:,i] if i<4 else q.mean(1)
        active=v[:,i].mean(0) if i<4 else v.mean((0,1))
        for j,k in enumerate(m["methods"]):
            rows.append(dict(wave=w,model=k,parents=256,offset_rms=energy,travel=travel,
                   speed_active=active[0],accel_active=active[1],**dict(zip(m["fields"],y[j].mean(0)))))
            if i and i<4:
                compare_models(k,w,m["waves"][0],y[j],q[j,0])
            if i==4:
                for l,s in enumerate(m["seeds"]):
                    seeds.append(dict(model=k,seed=s,**dict(zip(m["fields"],x[j,l].mean((0,1))))))
        for j,k in ((1,0),(1,2),(2,0),(1,5),(1,3),(1,4),(3,4)):
            compare_models(w,m["methods"][j],m["methods"][k],y[j],y[k])
    for key,values in (("order_summary",rows),("order_pairs",pairs),("order_seeds",seeds)):
        put(key,values,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
