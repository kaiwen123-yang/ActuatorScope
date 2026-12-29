"""Regression graph. All B18 rows and numerical invariants precede new MX comparisons."""
import json
from mx_core import *
from mx_flow import Task,dep,result

def plan():
    files=tuple([*source_files(),SRC/"handover39.py",TOP/"tools/r36/engine26.py",
                 TOP/"experiments/r39/handover_runs.csv"])
    jobs={f"old{i:02}":Task("mx_check.py",("b18",i,i+3),files=files) for i in range(0,24,3)}
    jobs.update({f"rpc{i:02}":Task("mx_check.py",("physics",i,i+16)) for i in range(0,96,16)})
    jobs["summary"]=Task("mx_gate.py",deps=tuple(jobs))
    return jobs

if __name__=="__main__":
    report={}
    for key,n in (("old",24),("rpc",96)):
        rows=[r for job in plan() if job.startswith(key)
              for r in json.loads((dep(job)/"result.json").read_text())]
        assert [r["i"] for r in rows]==list(range(n))
        val=np.array([r["values"] for r in rows])
        if key=="old":
            report.update(B18_trajectories=n*20,B18_scalars=int(val[:,0].sum()),B18_max=float(val[:,1].max()))
        else:
            report.update(poses=n,max_free=float(val[:,0].max()),max_tension=float(val[:,1].max()),
                          max_object_N=float(val[:,2].max()))
    result(report)
    print(report)
