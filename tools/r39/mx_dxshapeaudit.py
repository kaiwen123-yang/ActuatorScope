"""Reconcile all signed model receipts after the original summary used an incorrect field.
The original graph and failure are preserved. Do not retrain or change any model.
"""
from mx_dxshapefit import *
from mx_flow import digest

def validate():
    path=DIR/"dxshapefit"
    manifest=json.loads((path/"manifest.json").read_text())
    state=json.loads((path/"state.json").read_text())
    assert state["failed"]==["summary"]and state["done"]==12 and not state["running"]and not state["blocked"]
    assert all(digest(Path(k))==h for k,h in manifest["inputs"].items())
    rows=[]
    for seed in SEEDS:
        for kind in ALT:
            name=f"w_{kind}_{seed}"
            assert manifest["spec"][name]["args"]==[kind,seed]
            p=verify(path/name)
            r=json.loads((p/"result.json").read_text())
            assert (r["kind"],r["seed"],r["updates"],r["parents"])==(kind,seed,base.STEPS,base.BATCH)
            with np.load(p/"progress.npz")as a:
                assert a["history"].shape==(base.STEPS,2)and np.isfinite(a["history"]).all()
                assert np.isfinite(a["tune"]).all()
            m=base.load_net(p,kind)
            assert r["params"]==sum(v.numel()for v in m.parameters())
            assert all(base.torch.isfinite(v).all()for v in m.parameters())
            rows.append(r)
    return rows

def plan():
    files=FILES_SHAPE+("mx_dxshapefit.py",DIR/"dxshapefit/manifest.json",DIR/"dxshapefit/state.json")+tuple(
          DIR/"dxshapefit"/f"w_{k}_{s}"/"done.json"for s in SEEDS for k in ALT)
    return {"summary":Task("mx_dxshapeaudit.py",files=files)}

if __name__=="__main__":
    base.setup(40301)
    result(dict(runs=validate(),methods=ALT,seeds=SEEDS,first_summary="failed; use updates field"))
