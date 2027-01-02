"""Sign all directions before any execution on the development panels."""
from mx_tbbase import DEV,FIT,CAL,TF,DIR,TOP,Task,verify,dep,tag,read,asset,result,Path,os,sys,json,np
from mx_ycplan import initialize,collect,record
from mx_ylbank import sw_sample,plant,packseq
from tc_core import KIND,bank,preview,control,amplitude,T
from qx_stats import export
CF=TF+("tc_core.py","mx_tcplan.py","mx_ycplan.py","mx_tbref.py","mx_ujref.py","mx_tbdyn.py",
       TOP/"experiments/r39/tc_design.md",DIR/"tbbase/summary/done.json")
def request(s,m,w,r,i,x,n):
    a,h=collect(s,m,w,r,i,0)
    np.testing.assert_array_equal(h["cmd"],x["cmd"])
    v,c,p,geo,*_=record(a,h,n)
    np.testing.assert_array_equal(p,x["past"])
    alpha,meta,track,states=bank(x,v,geo)
    pred=preview(alpha,states,p)
    assert np.isfinite(pred).all()
    return dict(alpha=alpha,meta=meta,track=track,pred=pred)
def run(r,i,d,models,indices=range(3)):
    m,ws,n=models;s=sw_sample(r,i)
    out=packseq([request(s,m,ws[h][0],r,i,{k:q[h]for k,q in d.items()},n)for h in indices])
    plant.robot.cache_clear()
    return out
def plan():
    jobs={tag(r,i):Task("mx_tcplan.py",(r,i),files=CF+(asset(r,i),))for r,i in DEV}
    jobs["summary"]=Task("mx_tcplan.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in DEV]
        result(dict(n=len(a),solved=np.sum([v["solved"]for v in a],0).astype(int).tolist(),
                    nonzero=np.sum([v["nonzero"]for v in a],0).tolist(),kinds=KIND,peak=max(v["peak"]for v in a)))
    else:
        r,i=map(int,sys.argv[1:]);d=read(r,i);a=run(r,i,d,initialize())
        np.savez(out/"plan.npz",**a)
        size=abs(a["alpha"]@T.T).max(-1)
        result(dict(solved=a["meta"][...,0].sum(0).tolist(),nonzero=(size>1.e-10).sum(0).tolist(),peak=size.max()))
