"""Verify the A -> B -> C lock order. Quantify remaining action opportunities separately."""
from mx_joint import *
from mx_flow import write
from pathlib import Path
from collections import Counter

def run(path):
    verify_graph("joint",True)
    root=DIR/"joint"
    info=lambda job:json.loads((root/job/"done.json").read_text())
    prior=info("prior")["ended"]
    start=min(info(f"h{i}")["started"]for i in range(0,NTEST,SIZE_J))
    locked=info("lock")["ended"]
    scored=min(info(f"a{i}")["started"]for i in range(0,NTEST,SIZE_J))
    assert prior<=start<=locked<=scored
    q=np.load(verify(root/"lock")/"policy.npz")
    np.testing.assert_array_equal(np.load(verify(root/"prior")/"pre.npz")["choice"],q["action"])
    v=np.concatenate([np.load(verify(root/f"a{i}")/"outcomes.npz")["y"]for i in range(0,NTEST,SIZE_J)])
    with (verify(root/"summary")/"factorial.csv").open()as f:fact=list(csv.DictReader(f))
    # Re-index one physical branch at a time, no batched advanced indexing.
    for r in fact:
        records=[]
        j=EST.index(r["B"]);k=CONTROL.index(r["C"])
        for i in range(NTEST):
            prep=int(q["action"][i,j,k]) if r["A"]=="sense" else 0
            for side in range(2):
                c=int(q["choices"][i,side,prep,j,k])
                for s in (0,1):records.append(v[i,side,prep,j+1,c,s])
        d=np.mean(records,0)
        np.testing.assert_allclose([float(r[t])for t in FIELDS[:15]],d[:15],rtol=1.e-12,atol=1.e-12)
    summaries=[]
    for b,name in enumerate(EST):
        for j,action in enumerate(NAMES):
            costs=v[:,:,j,b+1,:,:,FIELDS.index("full")].mean(-1)
            d=costs[:,:,1]-costs[:,:,0]
            C=q["choices"][:,:,j,b]
            sel=np.take_along_axis(costs,C[...,1:2],2)[:,:,0]
            row=dict(estimator=name,prep=action,n=NTEST,arms=NTEST*2,integral_wins=int((d>0.).sum()),
                memory_wins=int((d<0.).sum()),reversal=int((d.prod(1)<0).sum()),
                predicted_change=int((C[...,0]!=C[...,1]).sum()),max_regret=(sel-costs.min(-1)).max(),
                mean_regret=(sel-costs.min(-1)).mean())
            summaries.append(row)
    path.mkdir(exist_ok=False)
    export(path/"mx_available.csv",summaries)
    for f in ("factorial","counterfactual","paired","probe"):
        (path/f"mx_joint_{f}.csv").write_bytes((verify(root/"summary")/(f+".csv")).read_bytes())
    write(path/"mx_joint.json",dict(pre_lock=prior,first_prefix=start,decision_lock=locked,first_execution=scored,
         replay_items=len(fact)*NTEST*4,summary=json.loads((verify(root/"summary")/"result.json").read_text())))

if __name__=="__main__":run(Path(sys.argv[1]))
