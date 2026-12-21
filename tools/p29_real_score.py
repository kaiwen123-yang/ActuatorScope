"""Rebuild P29 record-level amplitude and feedback checks without private frames."""
from pathlib import Path
import argparse,json
import numpy as np
from p26_score import ROOT,RES,sha
from p26_public_score import inputs
from p29_tables import put


def public(source,write):
    path=RES/"p29_public.npz"
    note=json.loads(path.with_suffix(".json").read_text())
    assert sha(path)==note["sha"] and sha(ROOT/"tools/p29_public.py")==note["code"]
    f=RES/"p26_public_data.json"
    meta=json.loads(f.read_text())
    assert sha(f)==note["source"] and sha(f.with_suffix(".npz"))==meta["sha"]
    assert all(sha(source/k)==v for k,v in meta["sources"].items())
    assert len(set(note["models"]))==66 and set(note["models"])<=set(dict(meta["fits"]))
    idx,lookup,groups=inputs(source)
    v=np.load(path,allow_pickle=False)["value"]
    assert v.shape==(430,3,13) and np.isfinite(v).all() and v[:,:,4].min()>=-1.e-5
    np.testing.assert_allclose(v[:,:,-1],np.load(f.with_suffix(".npz"),allow_pickle=False)["scores"][:,4,:,0],
                         rtol=2.e-6,atol=1.e-7)
    assert np.all(v[:,:,6:8]<=v[:,:,8:10]) and (v[:,:,10]<=v[:,:,11]).all()
    rows=[]
    for ds,split in sorted({k[:2] for k in idx}):
        ix=[j for j,k in enumerate(idx) if k[:2]==(ds,split)]
        a=v[ix];o=a.mean((0,1));n=a.sum((0,1));delta=a[:,:,1]-a[:,:,0]
        g=np.array([groups.get(idx[j],idx[j][2]) for j in ix])
        leave=[delta[g!=k].mean() for k in set(g) if (g!=k).any()]
        def ratio(u,v):return u/v if v else ""
        rows.append(dict(dataset=ds,split=split,files=len(ix),groups=len(set(g)),
             unit={"ced":"sensor","emps":"mm"}.get(ds,"mrad"),axes_windows=int(n[11]/3),
             positives=int(n[10]/3),mae_mean=o[0],mae_cost=o[1],delta=delta.mean(),
             pct=100.*delta.mean()/o[0],bias_mean=o[2],bias_cost=o[3],gap=o[4],
             recall_mean=ratio(n[6],n[10]),recall_cost=ratio(n[8],n[10]),
             fpr_mean=ratio(n[7],n[11]-n[10]),fpr_cost=ratio(n[9],n[11]-n[10]),
             fewer_files=int((delta.mean(1)<0.).sum()),better_seeds=int((delta.mean(0)<0.).sum()),
             leave_min=min(leave) if leave else "",leave_max=max(leave) if leave else ""))
    assert len(rows)==24
    put("public_summary",rows,write)


def ak(write):
    m=json.loads((RES/"p29_ak.json").read_text())
    assert m["offline"] and m["code"]==sha(ROOT/"tools/p29_ak.py")
    assert m["source"]==sha(RES/"p28_ak.json")
    assert len(m["rows"])==48 and sum(r["legs"] for r in m["legs"])==108 and len(m["turns"])==9
    summary=[]
    for wave in ("chirp","multisine"):
        for cond in ("normal","coarser","half","hidden_tail"):
            for name in ("fir","qvi"):
                data=[r for r in m["rows"] if (r["wave"],r["condition"],r["method"])==(wave,cond,name)]
                assert [r["repeat"] for r in data]==[1,2,3]
                vals={k:float(np.mean([r[k] for r in data])) for k in (
                   "q_deg","erpm","iq_A","q_mean_mae","q_cost_mae","iq_mean_mae","iq_cost_mae")}
                summary.append(dict(wave=wave,method=name,condition=cond,records=3,
                                    windows=sum(r["windows"] for r in data),**vals))
    for k,rows in (("ak_wave",summary),("ak_repeats",m["legs"]),("ak_turns",m["turns"])):
        put(k,rows,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=RES);p.add_argument("--write",action="store_true")
    a=p.parse_args();public(a.source,a.write);ak(a.write)
