"""Same controllers as jxpace. Only change the internal software schedule of the proposed controller."""
from jx_concurrent import *
from mx_jxpace import B,repeat,finish,run_stream,sw_sample,plant,save,load_control,pack
from mx_flow import Task,dep,verify_graph,verify,result
from base39 import export
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys

def paced(out):
    models=load_control(["fuse"]);runs=[]
    # The baseline banks are read only after all timed trials finish, by the separate compare node.
    with concurrent_worker(),ThreadPoolExecutor(1)as w,ThreadPoolExecutor(F_WORKERS)as p:
        w.submit(int,1).result();list(p.map(int,range(F_WORKERS)))
        for i in range(Z_SIZE):
            sample=sw_sample(Z_ROOT,i)
            a=run_stream(sample,models,"fuse",Z_MAIN,Z_ROOT,i,worker=w,pool=p,keep=True)
            np.testing.assert_array_equal(a["ms"][:,0]>50.,a["mask"])
            runs.append(a);plant.robot.cache_clear()
            if (i+1)%B==0:
                vals=pack(runs);runs=[]
                save(out/("c%d.npz"%(i+1-B)),**vals)
                print(i+1,vals["mask"].sum(),vals["decision"][:,5].sum(),flush=True)
    result(dict(n=Z_SIZE,method=Z_MAIN,workers=F_WORKERS))

def compare(out):
    def read(root):
        parts=[dict(np.load(root/("c%d.npz"%i)))for i in range(0,Z_SIZE,B)]
        return {k:np.concatenate([d[k]for d in parts])for k in ("bank","cmd","ms","mask","decision","y")}
    a=read(verify(DIR/"jxpace/timed"));b=read(dep("timed"))
    # Full banks must agree independent of plan acceptance, except a pre-launch miss.
    same=~a["mask"][:,:20].any(1)&~b["mask"][:,:20].any(1)
    np.testing.assert_array_equal(a["bank"][same],b["bank"][same])
    common=~a["mask"].any(1)&~b["mask"].any(1)&(a["decision"][:,2]==b["decision"][:,2])
    for key in ("cmd","y"):np.testing.assert_array_equal(a[key][common],b[key][common])
    d=b["decision"][:,0]-a["decision"][:,0]
    record=dict(n=len(d),banks=int(same.sum())*3,common=int(common.sum()),faster=int((d<0).sum()),
        median_delta_ms=float(np.median(d)),average_delta_ms=float(d.mean()),
        regained=int(((b["decision"][:,5]>0)&(a["decision"][:,5]==0)).sum()),
        lost=int(((b["decision"][:,5]==0)&(a["decision"][:,5]>0)).sum()))
    result(record)
def plan():
    verify_graph("jxpace",True)
    jobs={"timed":Task("mx_jxfast.py",("timed",),files=FC_FILES,cpu=F_WORKERS+2),
          "compare":Task("mx_jxfast.py",("compare",),("timed",))}
    for i in range(0,Z_SIZE,B):jobs["v"+str(i)]=Task("mx_jxfast.py",(i,),("timed",))
    jobs["summary"]=Task("mx_jxfast.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="timed":paced(out)
    elif key=="summary":finish(out)
    elif key=="compare":compare(out)
    else:repeat(int(key),out)
