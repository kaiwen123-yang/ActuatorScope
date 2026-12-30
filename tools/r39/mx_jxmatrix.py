"""Full 48-coordinate response of the feedback loop as a *training target*.
Only the estimator packet goes in permitted.npz. Each prediction must be sealed before scoring.
"""
import os,sys,json
from pathlib import Path
from jx_transfer import *
from dx_directional import FD_EPS
from mx_flow import Task,result,verify_graph,dep

XS={"fit":(4020061,288),"check":(4020062,72)}
BATCH_X=3
MXF=SENS_F+("mx_jxproject.py","jx_project.py",DIR/"jxproject/summary/done.json")
def chunks_x(key):
    return [key+str(i)for i in range(0,XS[key][1],BATCH_X)]
def sample_x(key,i,models):
    seed=XS[key][0];idx=case_number(key,i)
    sample=sw_sample(seed,idx)
    d,cmd,label,_=acquisition(sample,models,seed,idx)
    basis=reserved_basis(5)
    def test(move):
        run=run_stream(sample,models,"fuse","stay",seed,idx,replay=(np.zeros(64,bool),True),fixed=move)
        np.testing.assert_array_equal(run["cmd"][:25],cmd)
        assert int(run["decision"][6])==label
        return run["y"][FD_IDX]
    y=test(None);v=[];bend=[]
    for e in np.eye(48):
        offset=basis@e.reshape(8,6)*FD_EPS
        a=test(offset);b=test(-offset)
        v.append((a-b)/(2.*FD_EPS))
        bend.append(np.abs(a+b-2.*y))
    plant.robot.cache_clear()
    val=np.stack(v,-1)*d["column"]
    return d,dict(truth=val,id=idx,baseline=y,curvature=np.max(bend,0))
def chunk(key,start,out):
    models=load_control(["fuse"])
    d=[];labels=[]
    for j in range(start,start+BATCH_X):
        x,y=sample_x(key,j,models);d.append(x);labels.append(y)
        print(key,j,flush=True)
    x=pack(d);y=pack(labels)
    assert all(np.isfinite(q).all()for q in (*x.values(),*y.values()))
    save(out/"permitted.npz",**x)
    save(out/"target.npz",**y)
    result(dict(start=start,section=key,ids=y["id"].tolist(),feedback_calls=len(y["id"])*97))
def close():
    groups={}
    for key,(seed,n)in XS.items():
        rows=[json.loads((dep(k)/"result.json").read_text())for k in chunks_x(key)]
        ids=sum([r["ids"]for r in rows],[])
        assert len(ids)==len(set(ids))==n
        assert all(i==case_number(key,j)for j,i in enumerate(ids))
        groups[key]=dict(seed=seed,parents=n,families=np.bincount(np.array(ids)%4,minlength=4).tolist(),
            calls=sum(v["feedback_calls"]for v in rows))
    result(dict(step_rad=FD_EPS,rows=30,columns=48,groups=groups))
def plan():
    verify_graph("jxproject",True)
    jobs={name:Task("mx_jxmatrix.py",(key,int(name[len(key):])),files=MXF)for key in XS for name in chunks_x(key)}
    jobs["summary"]=Task("mx_jxmatrix.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1]
    if key=="summary":close()
    else:chunk(key,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
