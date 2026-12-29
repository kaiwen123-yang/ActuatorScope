"""Shaper model replay and tangent generation. This graph never opens true future labels."""
import json
from dx_mixture import *

def produce(g,split,out):
    x=packet_group(g);n=len(x["q"])
    rows=[];deriv=[]
    geo=None
    teach=split in ("train","tune")
    for i in range(n):
        d=at(x,i)
        if geo is None or not np.array_equal(d["q"],geo.q0):
            geo=Geometry(d["q"]);co=compile_geo(d)
        obs,response=run_features(d,co,geo,teach)
        if not teach:
            # Separate reference library, aware of the hard limit and direction-dependent deadzone.
            alt=compact(filter_bank(d,co,geo,True))
            obs.update({"hard_"+k:a for k,a in alt.items()})
        rows.append(obs)
        if teach:deriv.append(response)
        if i%8==7:print(g,i,flush=True)
    v=pack(rows)
    if split=="check":
        for y in v.values():np.testing.assert_array_equal(y[::5],y[4::5])
    assert all(np.isfinite(y).all()for y in v.values())
    save(out/"input.npz",**v)
    if teach:
        h=pack(deriv)
        assert np.isfinite(h["jac"]).all()and np.isfinite(h["base"]).all()
        save(out/"tangent.npz",**h)
    result(dict(group=g,n=n,split=split,teacher=teach))

def plan():
    verify_graph("dxshape",True)
    jobs={f"t{j}":Task("mx_dxmixture.py",("test",j),files=MFILES)for j in range(0,64,8)}
    deps=tuple(jobs)
    for split in FOLDS:
        for g in keys_shape(split):jobs[g]=Task("mx_dxmixture.py",(g,split),deps)
    jobs["summary"]=Task("mx_dxmixture.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    g=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if g=="test":
        i=int(sys.argv[2])
        checks=np.array([diagnostic(4014311,j)for j in range(i,i+8)])
        assert np.isfinite(checks).all()
        result(dict(first=i,errors=checks.tolist()))
    elif g=="summary":
        rows=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
        errs=np.array([e for a in rows if "errors"in a for e in a["errors"]])
        result(dict(seed=4014311,n=len(errs),shapes=SHAPES,dimensions=HDIMS,median=np.median(errs,0).tolist(),
                    p95=np.quantile(errs,.95,0).tolist(),maximum=errs.max(0).tolist(),
                    groups={k:sum(a["n"]for a in rows if a.get("split")==k)for k in FOLDS}))
    else:produce(g,sys.argv[2],out)
