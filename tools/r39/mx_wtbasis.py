"""Derive causal command anchors from legal histories only, before opening held directional responses."""
from wt_center import SRC,neural,project,local
from wt_limit import factors
from zs_basis import GROUP,person,prep_code,sw_sample,plant,keys,collect,weigh,load_control,ensemble,models,packseq
from zv_fast import compute,packet
from mx_wameasure import source
from mx_flow import DIR,Task,dep,result,verify
from qx_stats import export
import numpy as np,os,sys,json,time
from pathlib import Path
N=4
TYPES=("original","prior","coupled","recurrent")
SOURCES=tuple(dict.fromkeys(SRC+("wt_limit.py","mx_wtbasis.py","zv_fast.py","zs_basis.py","mx_wameasure.py",
    "mx_ztfit.py","zt_model.py","zt_input.py")))
def sources():
    return load_control(["fuse"]),weigh()[0][0],ensemble("joint"),models("tangent"),local("coupled"),local("recurrent")
def legal(w,x,b,g):
    wire=x["ref"][:,43:49]
    J=x["W"][:,43:49].reshape(234,60)
    z,a=neural(x,b);v,l=neural(x,g)
    curves=np.stack((wire,x["corrected"][:,43:49],z,v))
    aligned=[];transport=[];err=[];rate=[]
    chains=[];contacts=[];native=[]
    for i,t in enumerate(curves):
        projected=project(w,t)
        h,D,jc,e,loss,ch=factors(w,x,t,i==0)
        chains.append(ch);native.append(jc)
        contacts.append(np.sum((abs(np.diff(projected,axis=0))>.025-1.e-9)) + np.sum(abs(projected-w["args"][0][90:96])>.12-1.e-9))
        aligned.append(h);transport.append(D);err.extend([e,loss]);rate.append(abs(projected-t).max())
    checks=max(float(abs(aligned[0]-x["response"][0]).max()),max(err))
    product=max(float(abs(transport[0]@J-aligned[0]).max()),max(chains))
    assert abs(J-native[0]).max()<1.e-8 and product<1.e-6
    return dict(U=np.stack([project(w,t)for t in curves]),G=np.stack(aligned),D=np.stack(transport),
           du=np.stack((J,a,l)),gap=checks,chain=product,limits=rate,contacts=contacts,native=native)
def run(k,j,out):
    m,w,n,pri,B,G=sources();r=GROUP[k][0];rows=[]
    for t in range(j,j+N):
        i=person(k,t);s=sw_sample(r,i)
        path=verify(DIR/"zsdata"/("p"+source(k,t)))
        with np.load(path/"legal.npz")as f:
            cmd=f["cmd"][t%2];ref=f["h"][t%2]
        sub=[]
        for h,key in enumerate(keys(i)):
            a,d=collect(s,m,w,r,key,prep_code(k,t))
            np.testing.assert_array_equal(d["cmd"],cmd[h])
            ctx=compute(packet(a,d,n),pri);x=ctx[-1]
            np.testing.assert_array_equal(x["h"],ref[h])
            sub.append(legal(ctx[0][0],x,B,G))
        rows.append(packseq(sub));plant.robot.cache_clear()
    a=packseq(rows)
    assert a["G"].shape==(N,2,4,30,60)and a["gap"].max()<1.e-7
    assert all(np.isfinite(v).all()for v in a.values())
    np.savez(out/"anchors.npz",**a)
    result(dict(k=k,j=j,n=N,maxgap=a["gap"].max(),chain=a["chain"].max(),maximum=a["limits"].max()))
def jobs(k):return [k+str(j)for j in range(0,GROUP[k][1],N)]
def close(out):
    rows=[]
    for k,(r,n)in GROUP.items():
        a=[json.loads((dep(v)/"result.json").read_text())for v in jobs(k)]
        assert sum(t["n"]for t in a)==n
        rows.append(dict(split=k,root=r,n=n,maxgap=max(v["maxgap"]for v in a),
              chain=max(v["chain"]for v in a),max_projection=max(v["maximum"]for v in a)))
    export(out/"checks.csv",rows)
    result(dict(n=sum(v["n"]for v in rows),trajectories=2*4*sum(v["n"]for v in rows),
       chain=max(v["chain"]for v in rows),gap=max(v["maxgap"]for v in rows)))
def plan():
    q={}
    for k,(r,n)in GROUP.items():
        for j in range(0,n,N):
            fs=SOURCES+tuple(DIR/"zsdata"/("p"+source(k,t))/"done.json"for t in range(j,j+N,2))
            q[k+str(j)]=Task("mx_wtbasis.py",(k,j),files=fs)
    q["summary"]=Task("mx_wtbasis.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(sys.argv[1],int(sys.argv[2]),out)
