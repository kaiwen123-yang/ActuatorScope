"""Time-resolved physical sensitivity of all observation intervals, before peak selection.
Same independent simulation prefixes as ZS. Does not read the finite-difference teacher."""
from zs_basis import GROUP,FILES,person,prep_code,keys,plant,sw_sample,ensemble,collect,record,load_control,weigh,DIR,basis,matrix,np
from zp_move import linearize
from mx_flow import Task,result,verify,dep
from pathlib import Path
import os,sys,json
N=12
TF=FILES+("mx_ztbasis.py",)
def batches(k):return [k+str(i)for i in range(0,GROUP[k][1],N)]
def sequence(k,j,m,w,nets):
    r=GROUP[k][0];i=person(k,j);s=sw_sample(r,i)
    output=[];hold=[];lag=[]
    for x in keys(i):
        a,d=collect(s,m,w,r,x,prep_code(k,j))
        v,ctx,*_=record(a,d,nets)
        raw,W=linearize(v)
        val=(W.reshape(-1,234)@matrix()).reshape(39,49,60)
        outside=(np.cumsum(basis(),0)==0.).repeat(6,axis=1)
        gap=np.abs(val.transpose(0,2,1)[outside]).max()
        assert gap<1.e-10,gap
        output.append(val.astype("f"));hold.append(raw["trace"]);lag.append(gap)
    plant.robot.cache_clear()
    return np.stack(output),np.stack(hold),max(lag)
def trace(k,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("joint")
    curves,anchor,err=zip(*(sequence(k,i,m,w,nets)for i in range(j,j+N)))
    assert np.isfinite(curves).all()
    np.savez(out/"vectors.npz",jac=curves,ref=anchor)
    result(dict(n=N,part=k,first=j,causal=float(max(err))))
def plan():
    jobs={k+str(i):Task("mx_ztbasis.py",(k,i),files=TF)for k,(_,n)in GROUP.items()for i in range(0,n,N)}
    jobs["summary"]=Task("mx_ztbasis.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":
        values=[json.loads((dep(t)/"result.json").read_text())for k in GROUP for t in batches(k)]
        result(dict(n=sum(x["n"]for x in values),causal=max(x["causal"]for x in values)))
    else:trace(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
