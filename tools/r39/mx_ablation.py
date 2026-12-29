"""Check chronology and completeness of feedback.finetune before public aggregates."""
from mx_flow import DIR,verify,verify_graph,write
from base39 import export
from pathlib import Path
from collections import Counter
import csv
import json
import sys
import numpy as np

def run(path,recovered=False):
    for k in ("branches","finetune","recheck" if recovered else "dualcheck"):verify_graph(k,True)
    if recovered:
        from mx_rescore import recover
        assert len(recover())==44
    root=DIR/("feedback" if recovered else "dualcheck")
    plan=json.loads((root/"manifest.json").read_text())["spec"]
    info=lambda k:json.loads((root/k/"done.json").read_text())
    lock=max(info(k)["ended"]for k in plan if k.startswith("m_"))
    run=min(info(k)["started"]for k in plan if k.startswith("t"))
    assert lock<=run
    checked=0
    for k in plan:
        if k.startswith("m_"):
            f=verify(root/k)
            with np.load(f/"forecast.npz")as d:
                indices=d["choice"]
                assert indices.shape==(3,128,16,2,3)
                assert np.isfinite(d["y"]).all()
                for i in (0,12):
                    np.testing.assert_array_equal(indices[:,:,i],indices[:,:,i+1])
                    checked+=indices[:,:,i].size
    fitness=verify(DIR/"finetune"/"summary")
    stats=json.loads((fitness/"result.json").read_text())
    data=verify((DIR/"recheck" if recovered else root)/"summary")
    rows=list(csv.DictReader((data/"intervention.csv").open()))
    result=json.loads((data/"result.json").read_text())
    assert len(rows)==result["tests"] and checked==55296 and stats["updates"]==30720
    path.mkdir(exist_ok=False)
    for k in ("intervention","prediction","effects","control","phase"):
        (path/("mx_tune_"+k+".csv")).write_bytes((data/(k+".csv")).read_bytes())
    write(path/"mx_tune.json",dict(check=result,last_lock=lock,first_truth=run,equal_early=checked,training=stats))
    outs=[]
    for law in (.18,.32):
        for label in ("trace","pair"):
            for cost in ("cost","interaction","action","q_mrad","tau_Nm","contact_N"):
                a=[r for r in rows if r["model"].endswith("_"+label) and float(r["law"])==law and r["metric"]==cost]
                good=sum(float(r["hi"])<0 for r in a)
                bad=sum(float(r["lo"])>0 for r in a)
                outs.append(dict(law=law,contrast=label,metric=cost,n=len(a),better=good,worse=bad,unclear=len(a)-good-bad))
    export(path/"mx_tune_counts.csv",outs)
    print(lock,run,checked,result)
if __name__=="__main__":run(Path(sys.argv[1]),"--recovered" in sys.argv)
